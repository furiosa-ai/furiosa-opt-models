//! Stacked-weight batched SwiGLU mixture-of-experts leaf with DM-resident fusion and FP8 E4M3 weights.
//!
//! - Compacts active tokens per expert across slices in parallel, loads each active expert's packed
//!   FP8 weights once for all its waves, gathers activations directly into `gate_up`'s slice layout,
//!   fuses `gate_up -> SwiGlu -> down` in DM with on-chip switch broadcast, and scatters 256-B bursts.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use super::stacked::{StackedFp8, StackedSwiGlu};
use crate::Op;
use crate::ops::linear::kernel::Rounded;
use crate::ops::routing::Routes;
use crate::ops::swiglu::Term;
use crate::ops::vector::{Quantization, Silu as _};
use crate::tensor::scalar::Value;

type Cluster = m![1 # 2];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

axes![
    RowHalves = 2,
    CombineRows = 32,
    FeatureParts = 16,
    ClusterHalf = 2,
    ZeroPair = 2,
    ZeroSlices = 256,
    DirectGuWave = 16,
    DirectDownWave = 8,
    DirectTinyCap = 4,
    DirectSmallCap = 16,
    SuperGroup = 8,
    PairGroup = 16
];

#[derive(Clone, Debug)]
struct HgWidth<W>(PhantomData<W>);

impl<W: AxisName> AxisName for HgWidth<W> {
    const NAME: Ident = Ident::new("HgWidth");
    const SIZE: usize = if W::SIZE <= 16 {
        SuperGroup::SIZE / 2
    } else {
        SuperGroup::SIZE / 4
    };
}

type Hgw<W> = Symbol<HgWidth<W>>;

#[derive(Clone, Debug)]
struct ZeroSliceElems<H>(PhantomData<H>);

impl<H: AxisName> AxisName for ZeroSliceElems<H> {
    const NAME: Ident = Ident::new("ZeroSliceElems");
    const SIZE: usize = {
        assert!(H::SIZE >= 256 && H::SIZE.is_multiple_of(256));
        H::SIZE / 16
    };
}

type Zse<H> = Symbol<ZeroSliceElems<H>>;

#[derive(Clone, Debug)]
struct HalfRowsVecs<R>(PhantomData<R>);

impl<R: AxisName> AxisName for HalfRowsVecs<R> {
    const NAME: Ident = Ident::new("HalfRowsVecs");
    const SIZE: usize = {
        assert!(R::SIZE >= 16 && R::SIZE.is_multiple_of(16));
        R::SIZE / 16
    };
}

#[derive(Clone, Debug)]
struct ConstLen<const K: usize>;

impl<const K: usize> AxisName for ConstLen<K> {
    const NAME: Ident = Ident::new("ConstLen");
    const SIZE: usize = K;
}

type Cl<const K: usize> = Symbol<ConstLen<K>>;

#[derive(Clone, Debug)]
struct PaddedBlocks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for PaddedBlocks<R> {
    const NAME: Ident = Ident::new("PaddedBlocks");
    const SIZE: usize = {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(CombineRows::SIZE));
        let base = R::SIZE / CombineRows::SIZE;
        if base.is_multiple_of(2) {
            base + 2
        } else {
            base + 1
        }
    };
}

#[derive(Clone, Debug)]
struct SlotCap<R, K>(PhantomData<(R, K)>);

impl<R: AxisName, K: AxisName> AxisName for SlotCap<R, K> {
    const NAME: Ident = Ident::new("SlotCap");
    const SIZE: usize = PaddedBlocks::<R>::SIZE * CombineRows::SIZE * K::SIZE;
}

#[derive(Clone, Debug)]
struct FeatureChunk<H>(PhantomData<H>);

impl<H: AxisName> AxisName for FeatureChunk<H> {
    const NAME: Ident = Ident::new("FeatureChunk");
    const SIZE: usize = {
        assert!(H::SIZE > 0 && H::SIZE.is_multiple_of(FeatureParts::SIZE * 16));
        H::SIZE / FeatureParts::SIZE
    };
}

#[derive(Clone, Debug)]
struct MaxWaves<R, W>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for MaxWaves<R, W> {
    const NAME: Ident = Ident::new("MaxWaves");
    const SIZE: usize = {
        assert!(W::SIZE > 0 && W::SIZE.is_power_of_two() && R::SIZE.is_multiple_of(W::SIZE));
        R::SIZE / W::SIZE
    };
}

#[derive(Clone, Debug)]
pub(crate) struct Half<X>(PhantomData<X>);

impl<X: AxisName> AxisName for Half<X> {
    const NAME: Ident = Ident::new("Half");
    const SIZE: usize = {
        assert!(X::SIZE >= 2 && X::SIZE.is_multiple_of(2));
        X::SIZE / 2
    };
}

#[derive(Clone, Debug)]
pub struct BlockedGuK<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for BlockedGuK<H, I> {
    const NAME: Ident = Ident::new("GuK");
    const SIZE: usize = {
        let mut k = 32;
        while k <= H::SIZE {
            if H::SIZE.is_multiple_of(k) {
                let parts = H::SIZE / k;
                if parts <= 256 && 256usize.is_multiple_of(parts) {
                    let blocks = 256 / parts;
                    let gather = k * SuperGroup::SIZE;
                    if I::SIZE.is_multiple_of(blocks * 16)
                        && H::SIZE.is_multiple_of(gather)
                        && 256usize.is_multiple_of((H::SIZE / gather) * SuperGroup::SIZE)
                    {
                        break;
                    }
                }
            }
            k += 16;
        }
        assert!(k <= H::SIZE);
        k
    };
}

#[derive(Clone, Debug)]
pub(crate) struct GatherH<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for GatherH<H, I> {
    const NAME: Ident = Ident::new("GatherH");
    const SIZE: usize = BlockedGuK::<H, I>::SIZE * SuperGroup::SIZE;
}

#[derive(Clone, Debug)]
pub struct BlockedGuBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for BlockedGuBlock<H, I> {
    const NAME: Ident = Ident::new("GuBlock");
    const SIZE: usize = {
        let parts = H::SIZE / BlockedGuK::<H, I>::SIZE;
        assert!(parts > 0 && parts <= 256 && 256usize.is_multiple_of(parts));
        let blocks = 256 / parts;
        assert!(I::SIZE.is_multiple_of(blocks * 16));
        I::SIZE / blocks
    };
}

#[derive(Clone, Debug)]
pub struct BlockedDownK<I>(PhantomData<I>);

impl<I: AxisName> AxisName for BlockedDownK<I> {
    const NAME: Ident = Ident::new("DownK");
    const SIZE: usize = {
        let mut k = 16;
        while k <= I::SIZE {
            if I::SIZE.is_multiple_of(k) && 256usize.is_multiple_of(I::SIZE / k) {
                break;
            }
            k += 16;
        }
        assert!(k <= I::SIZE);
        k
    };
}

#[derive(Clone, Debug)]
pub(crate) struct DownI16<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownI16<I> {
    const NAME: Ident = Ident::new("DownI16");
    const SIZE: usize = I::SIZE / BlockedDownK::<I>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct DownHParts<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownHParts<I> {
    const NAME: Ident = Ident::new("DownHParts");
    const SIZE: usize = 256 / DownI16::<I>::SIZE;
}

#[derive(Clone, Debug)]
pub struct BlockedDownHBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for BlockedDownHBlock<H, I> {
    const NAME: Ident = Ident::new("DownHBlock");
    const SIZE: usize = {
        let parts = DownHParts::<I>::SIZE;
        assert!(H::SIZE >= parts * 16 && H::SIZE.is_multiple_of(parts * 16));
        H::SIZE / parts
    };
}

#[derive(Clone, Debug)]
pub(crate) struct DownIdle<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for DownIdle<I, W> {
    const NAME: Ident = Ident::new("DownIdle");
    const SIZE: usize = {
        let wg = W::SIZE / 8;
        let parts = DownI16::<I>::SIZE;
        assert!(W::SIZE >= 8 && W::SIZE.is_multiple_of(8) && parts.is_multiple_of(wg));
        parts / wg
    };
}

#[derive(Clone, Debug)]
pub(crate) struct DownGrpIdle<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownGrpIdle<I> {
    const NAME: Ident = Ident::new("DownGrpIdle");
    const SIZE: usize = {
        let parts = DownI16::<I>::SIZE;
        assert!(parts.is_multiple_of(SuperGroup::SIZE));
        parts / SuperGroup::SIZE
    };
}

#[derive(Clone, Debug)]
pub(crate) struct WgBatch<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for WgBatch<I, W> {
    const NAME: Ident = Ident::new("WgBatch");
    const SIZE: usize = {
        let full = SuperGroup::SIZE * W::SIZE;
        let max_slice = DownI16::<I>::SIZE * 8;
        let max_w = if max_slice <= 64 { max_slice } else { 64 };
        let batch = if full <= max_w { full } else { max_w };
        assert!(full.is_multiple_of(batch) && batch.is_multiple_of(8));
        batch
    };
}

#[derive(Clone, Debug)]
pub(crate) struct WgSteps<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for WgSteps<I, W> {
    const NAME: Ident = Ident::new("WgSteps");
    const SIZE: usize = (SuperGroup::SIZE * W::SIZE) / WgBatch::<I, W>::SIZE;
}

type Mw<R, W> = Symbol<MaxWaves<R, W>>;
type Pb<R> = Symbol<PaddedBlocks<R>>;
type Sc<R, K> = Symbol<SlotCap<R, K>>;
type Fc<H> = Symbol<FeatureChunk<H>>;
type Gk<H, I> = Symbol<BlockedGuK<H, I>>;
type Gh<H, I> = Symbol<GatherH<H, I>>;
type Gb<H, I> = Symbol<BlockedGuBlock<H, I>>;
type Dk<I> = Symbol<BlockedDownK<I>>;
type Dhb<H, I> = Symbol<BlockedDownHBlock<H, I>>;
type Di<I, W> = Symbol<DownIdle<I, W>>;
type Dgi<I> = Symbol<DownGrpIdle<I>>;
type ExpCluster<E> = m![E % PairGroup / SuperGroup];

#[derive(Clone, Debug)]
pub(crate) struct GuCopyParts<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for GuCopyParts<H, I> {
    const NAME: Ident = Ident::new("GuCopyParts");
    const SIZE: usize = H::SIZE / BlockedGuK::<H, I>::SIZE;
}

#[derive(Clone, Debug)]
pub(crate) struct ScatterPack<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for ScatterPack<H, I> {
    const NAME: Ident = Ident::new("ScatterPack");
    const SIZE: usize = {
        let parts = DownHParts::<I>::SIZE;
        let dhb = BlockedDownHBlock::<H, I>::SIZE;
        let dgi = DownGrpIdle::<I>::SIZE;
        if dgi == 1 && dhb * 2 < 256 && parts >= 8 && parts.is_multiple_of(8) {
            8
        } else {
            1
        }
    };
}

#[derive(Clone, Debug)]
pub(crate) struct ScatterH<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for ScatterH<H, I> {
    const NAME: Ident = Ident::new("ScatterH");
    const SIZE: usize = BlockedDownHBlock::<H, I>::SIZE * ScatterPack::<H, I>::SIZE;
}

type Sp<H, I> = Symbol<ScatterPack<H, I>>;
type Sh<H, I> = Symbol<ScatterH<H, I>>;
type Gcp<H, I> = Symbol<GuCopyParts<H, I>>;
type Dhp<I> = Symbol<DownHParts<I>>;

type GuSlices<H, I> = m![I / ({ Gb<H, I> }), H / ({ Gk<H, I> })];
type GuScaleCopySlices<H, I> = m![I / ({ Gb<H, I> }), { Gcp<H, I> }];
type GuKept<H, I> = m![I / ({ Gb<H, I> }), 1 # ({ Gcp<H, I> })];
type DownKept<I> = m![I / ({ Dk<I> }), 1 # ({ Dhp<I> })];
type DownSlices<H, I> = m![H / ({ Dhb<H, I> }), I / ({ Dk<I> })];
type DownOutSlices<H, I, W> = m![H / ({ Dhb<H, I> }), W / 8, 1 # ({ Di<I, W> })];
type DownOutGrpSlices<E, H, I> = m![
    H / ({ Dhb<H, I> }),
    E % SuperGroup,
    1 # ({ Dgi<I> })
];

/// Stacked FP8 E4M3 `gate_up` layout: `8x8` W8A8 fetch packets grouped by pair-group, expert cluster, and slice.
pub type GuBlockedPackets<E, H, I> = m![
    E / PairGroup,
    E % PairGroup / SuperGroup,
    I / ({ Gb<H, I> }),
    H / ({ Gk<H, I> }),
    E % SuperGroup,
    I % ({ Gb<H, I> }) / 16,
    Term,
    I % 16 / 8,
    H % ({ Gk<H, I> }) / 8,
    I % 8,
    H % 8
];

/// Stacked FP32 per-row scales for `gate_up`, grouped by expert cluster and slice for one-shot DM preload.
pub type GuScaleBlockLayout<E, H, I> = m![
    E % PairGroup / SuperGroup,
    I / ({ Gb<H, I> }),
    E / PairGroup,
    E % SuperGroup,
    I % ({ Gb<H, I> }) / 16,
    Term,
    I % 16
];

/// Stacked FP8 E4M3 `down` layout: `8x4` fetch packets grouped by pair-group, expert cluster, and 256 slices.
pub type DownBlockedPackets<E, H, I> = m![
    E / PairGroup,
    E % PairGroup / SuperGroup,
    H / ({ Dhb<H, I> }),
    I / ({ Dk<I> }),
    E % SuperGroup,
    H % ({ Dhb<H, I> }) / 8,
    I % ({ Dk<I> }) / 4,
    H % 8,
    I % 4
];

/// Stacked FP32 per-row scales for `down`, grouped by expert cluster and output slice for one-shot DM preload.
pub type DownScaleBlockLayout<E, H, I> = m![
    E % PairGroup / SuperGroup,
    H / ({ Dhb<H, I> }),
    E % SuperGroup,
    E / PairGroup,
    H % ({ Dhb<H, I> })
];

type ExpertRow<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type ExpertRowOp<D, E, C> = VrfTensor<D, C, Cluster, m![E # 256], m![1 # 8]>;
type ExpertPair<D, E, C> = DmTensor<D, C, Cluster, m![E # 256], m![1 # 2]>;
type ExpertPacked<D, E, R, C> = DmTensor<D, C, Cluster, m![E # 256], m![R / 8, R % 8]>;
type ExpertPackedOp<D, E, R, C> = VrfTensor<D, C, Cluster, m![E # 256], m![R / 8, R % 8]>;
type ExpertHalfVec<D, E, R, C> =
    DmTensor<D, C, Cluster, m![E # 256], m![{ Symbol<HalfRowsVecs<R>> }, 8]>;
type ExpertHalfVecOp<D, E, R, C> =
    VrfTensor<D, C, Cluster, m![E # 256], m![{ Symbol<HalfRowsVecs<R>> }, 8]>;
type Hrv<R> = Symbol<HalfRowsVecs<R>>;

/// Repack `[Chips, E, Term(2), I, H]` FP8 E4M3 weights into [`GuBlockedPackets`] in parallel.
pub fn pack_blocked_gate_up_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { GuBlockedPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    let pair_sz = PairGroup::SIZE;
    let grp_sz = SuperGroup::SIZE;
    assert!(E::SIZE.is_multiple_of(pair_sz));
    let gu_block = BlockedGuBlock::<H, I>::SIZE;
    let gu_blocks = I::SIZE / gu_block;
    let gu_k = BlockedGuK::<H, I>::SIZE;
    let h32s = H::SIZE / gu_k;
    let h8_blks = gu_k / 8;
    let sub_i16s = gu_block / 16;
    let exp_elems = 2 * I::SIZE * H::SIZE;
    let pair_elems = pair_sz * exp_elems;
    let total_pairs = Chips::SIZE * (E::SIZE / pair_sz);
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_pair: usize| {
        for (local, pair_dst) in dst_slice.chunks_exact_mut(pair_elems).enumerate() {
            let g_pair = start_pair + local;
            let pair_base_exp = g_pair * pair_sz;
            let mut out = 0usize;
            for cl_e in 0..2 {
                for blk_i in 0..gu_blocks {
                    for h32 in 0..h32s {
                        for ge in 0..grp_sz {
                            let src_base = (pair_base_exp + cl_e * grp_sz + ge) * exp_elems;
                            for sub_i16 in 0..sub_i16s {
                                for term in 0..2 {
                                    for i16_8 in 0..2 {
                                        for h8_blk in 0..h8_blks {
                                            for i8 in 0..8 {
                                                let i = blk_i * gu_block
                                                    + sub_i16 * 16
                                                    + i16_8 * 8
                                                    + i8;
                                                let h = h32 * gu_k + h8_blk * 8;
                                                let s =
                                                    src_base + (term * I::SIZE + i) * H::SIZE + h;
                                                pair_dst[out..out + 8]
                                                    .copy_from_slice(&src[s..s + 8]);
                                                out += 8;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_pairs >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_pairs.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * pair_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, Term(2), I]` FP32 scales into [`GuScaleBlockLayout`].
pub fn pack_blocked_gate_up_scales<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { GuScaleBlockLayout<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE;
    assert_eq!(src.len(), total);
    let pair_sz = PairGroup::SIZE;
    let grp_sz = SuperGroup::SIZE;
    let num_pairs = E::SIZE / pair_sz;
    let gu_block = BlockedGuBlock::<H, I>::SIZE;
    let gu_blocks = I::SIZE / gu_block;
    let sub_i16s = gu_block / 16;
    let mut dst = Vec::with_capacity(total);
    for chip in 0..Chips::SIZE {
        for cl_e in 0..2 {
            for blk_i in 0..gu_blocks {
                for pgrp in 0..num_pairs {
                    for ge in 0..grp_sz {
                        let e = pgrp * pair_sz + cl_e * grp_sz + ge;
                        let base = (chip * E::SIZE + e) * 2 * I::SIZE;
                        for sub_i16 in 0..sub_i16s {
                            let i_base = blk_i * gu_block + sub_i16 * 16;
                            for term in 0..2 {
                                let s = base + term * I::SIZE + i_base;
                                dst.extend_from_slice(&src[s..s + 16]);
                            }
                        }
                    }
                }
            }
        }
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H, I]` FP8 E4M3 weights into [`DownBlockedPackets`] in parallel.
pub fn pack_blocked_down_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { DownBlockedPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE * I::SIZE;
    assert_eq!(src.len(), total);
    let pair_sz = PairGroup::SIZE;
    let grp_sz = SuperGroup::SIZE;
    assert!(E::SIZE.is_multiple_of(pair_sz));
    let down_k = BlockedDownK::<I>::SIZE;
    let i16s = DownI16::<I>::SIZE;
    let i4_blks = down_k / 4;
    let h_parts = DownHParts::<I>::SIZE;
    let h_block = BlockedDownHBlock::<H, I>::SIZE;
    let h8_blks = h_block / 8;
    let exp_elems = H::SIZE * I::SIZE;
    let pair_elems = pair_sz * exp_elems;
    let total_pairs = Chips::SIZE * (E::SIZE / pair_sz);
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_pair: usize| {
        for (local, pair_dst) in dst_slice.chunks_exact_mut(pair_elems).enumerate() {
            let g_pair = start_pair + local;
            let pair_base_exp = g_pair * pair_sz;
            let mut out = 0usize;
            for cl_e in 0..2 {
                for h_blk in 0..h_parts {
                    for i16 in 0..i16s {
                        for ge in 0..grp_sz {
                            let src_base = (pair_base_exp + cl_e * grp_sz + ge) * exp_elems;
                            for h8_blk in 0..h8_blks {
                                for i4 in 0..i4_blks {
                                    for h8 in 0..8 {
                                        let h = h_blk * h_block + h8_blk * 8 + h8;
                                        let i = i16 * down_k + i4 * 4;
                                        let s = src_base + h * I::SIZE + i;
                                        pair_dst[out..out + 4].copy_from_slice(&src[s..s + 4]);
                                        out += 4;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_pairs >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_pairs.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * pair_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H]` FP32 scales into [`DownScaleBlockLayout`].
pub fn pack_blocked_down_scales<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { DownScaleBlockLayout<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    let pair_sz = PairGroup::SIZE;
    let grp_sz = SuperGroup::SIZE;
    let num_pairs = E::SIZE / pair_sz;
    let h_parts = DownHParts::<I>::SIZE;
    let h_block = BlockedDownHBlock::<H, I>::SIZE;
    let mut dst = Vec::with_capacity(total);
    for chip in 0..Chips::SIZE {
        for cl_e in 0..2 {
            for h_blk in 0..h_parts {
                let h_base = h_blk * h_block;
                for ge in 0..grp_sz {
                    for pgrp in 0..num_pairs {
                        let e = pgrp * pair_sz + cl_e * grp_sz + ge;
                        let s = (chip * E::SIZE + e) * H::SIZE + h_base;
                        dst.extend_from_slice(&src[s..s + h_block]);
                    }
                }
            }
        }
    }
    HostTensor::from_vec(dst)
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<
            Experts,
            Hidden,
            Intermediate,
            Chips,
            GuCodes,
            GuScales,
            DownCodes,
            DownScales,
            true,
        >,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuBlockedPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownBlockedPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    fn run_live(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        routes: &Routes<Rows, TopK, Chips>,
        live: Option<&Value<Chips>>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        const {
            assert!(Rows::SIZE >= 16 && Rows::SIZE <= 512 && Rows::SIZE.is_power_of_two());
            assert!(
                Experts::SIZE >= PairGroup::SIZE
                    && Experts::SIZE <= 256
                    && Experts::SIZE.is_multiple_of(PairGroup::SIZE)
            );
            assert!(TopK::SIZE > 0 && TopK::SIZE <= 256);
            assert!(Wave::SIZE >= 8 && Wave::SIZE <= 32 && Wave::SIZE.is_multiple_of(8));
            assert!(
                Intermediate::SIZE >= 32
                    && Intermediate::SIZE <= 2048
                    && Intermediate::SIZE.is_multiple_of(32)
            );
            assert!(BlockedDownHBlock::<Hidden, Intermediate>::SIZE >= 16);
        }

        type GuCodesGrpDm<E, H, I, C, Cl> = DmTensor<
            f8e4m3,
            C,
            Cl,
            GuSlices<H, I>,
            m![
                E % SuperGroup,
                I % ({ Gb<H, I> }) / 16,
                Term,
                I % 16 / 8,
                H % ({ Gk<H, I> }) / 8,
                I % 8,
                H % 8
            ],
        >;
        type GuCodesDm<H, I, C, Cl> = DmTensor<
            f8e4m3,
            C,
            Cl,
            GuSlices<H, I>,
            m![
                I % ({ Gb<H, I> }) / 16,
                Term,
                I % 16 / 8,
                H % ({ Gk<H, I> }) / 8,
                I % 8,
                H % 8
            ],
        >;
        type GatherXGrpDm<E, H, I, W, C, Cl> = DmTensor<
            bf16,
            C,
            Cl,
            m![256 / (H / ({ Gh<H, I> })) / SuperGroup, H / ({ Gh<H, I> }), E % SuperGroup],
            m![W, H % ({ Gh<H, I> })],
        >;
        type UnpackedXGrpDm<E, H, I, W, C, Cl> = DmTensor<
            bf16,
            C,
            Cl,
            GuSlices<H, I>,
            m![W, H % ({ Gk<H, I> }) / 16, E % SuperGroup, H % 16],
        >;
        type BatchXDm<H, I, W, C, Cl> = DmTensor<
            bf16,
            C,
            Cl,
            m![256 / (H / ({ Gk<H, I> })), H / ({ Gk<H, I> })],
            m![W, H % ({ Gk<H, I> })],
        >;
        type BatchXF8GrpDm<E, H, I, W, C, Cl> =
            DmTensor<f8e4m3, C, Cl, GuSlices<H, I>, m![E % SuperGroup, W, H % ({ Gk<H, I> })]>;
        type BatchXF8Dm<H, I, W, C, Cl> =
            DmTensor<f8e4m3, C, Cl, GuSlices<H, I>, m![W, H % ({ Gk<H, I> })]>;
        type XScaleKeptGrpDm<E, H, I, W, C, Cl> =
            DmTensor<f32, C, Cl, GuKept<H, I>, m![E % SuperGroup, W]>;
        type XScaleKeptDm<H, I, W, C, Cl> = DmTensor<f32, C, Cl, GuKept<H, I>, m![W]>;
        type DownCodesGrpDm<E, H, I, C, Cl> = DmTensor<
            f8e4m3,
            C,
            Cl,
            DownSlices<H, I>,
            m![
                E % SuperGroup,
                H % ({ Dhb<H, I> }) / 8,
                I % ({ Dk<I> }) / 4,
                H % 8,
                I % 4
            ],
        >;
        type DownCodesDm<H, I, C, Cl> = DmTensor<
            f8e4m3,
            C,
            Cl,
            DownSlices<H, I>,
            m![H % ({ Dhb<H, I> }) / 8, I % ({ Dk<I> }) / 4, H % 8, I % 4],
        >;
        type GuOutDm<H, I, W, C, Cl> =
            DmTensor<bf16, C, Cl, GuKept<H, I>, m![I % ({ Gb<H, I> }) / 16, Term, W, I % 16]>;
        type MidGrpDm<E, H, I, W, C, Cl> = DmTensor<
            bf16,
            C,
            Cl,
            GuKept<H, I>,
            m![I % ({ Gb<H, I> }) / 16, E % SuperGroup, W, I % 16],
        >;
        type MidDm<H, I, W, C, Cl> =
            DmTensor<bf16, C, Cl, GuKept<H, I>, m![I % ({ Gb<H, I> }) / 16, W, I % 16]>;
        type MidLocalGrpDm<E, H, I, W, C, Cl> = DmTensor<
            bf16,
            C,
            Cl,
            DownSlices<H, I>,
            m![I % ({ Dk<I> }) / 16, E % SuperGroup, W, I % 16],
        >;
        type MidLocalDm<H, I, W, C, Cl> =
            DmTensor<bf16, C, Cl, DownSlices<H, I>, m![I % ({ Dk<I> }) / 16, W, I % 16]>;
        type DownOutGrpDm<E, H, I, W, C, Cl> =
            DmTensor<bf16, C, Cl, DownOutGrpSlices<E, H, I>, m![W, H % ({ Dhb<H, I> })]>;
        type DownOutDm<H, I, W, C, Cl> =
            DmTensor<bf16, C, Cl, DownOutSlices<H, I, W>, m![W % 8, H % ({ Dhb<H, I> })]>;

        let gu_codes_all = self.weights.gate_up_codes.borrow();
        let gu_scales_all = self.weights.gate_up_scales.borrow();
        let down_codes_all = self.weights.down_codes.borrow();
        let down_scales_all = self.weights.down_scales.borrow();

        type XTrf<H, I, W, C, Cl> = TrfTensor<
            f8e4m3,
            C,
            Cl,
            GuSlices<H, I>,
            m![W % 8],
            m![W / 8 / 2, H % ({ Gk<H, I> }) / 16, W / 8 % 2, H % 16],
        >;
        type GuScaleVrf<H, I, C, Cl> = VrfTensor<
            f32,
            C,
            Cl,
            GuKept<H, I>,
            m![I % ({ Gb<H, I> }) / 16, Term, I % 16 / 8, I % 8],
        >;
        type GuActScaleVrf<H, I, W, C, Cl> = VrfTensor<f32, C, Cl, GuKept<H, I>, m![W / 8, W % 8]>;
        type MidTrf<H, I, W, C, Cl> =
            TrfTensor<bf16, C, Cl, DownSlices<H, I>, m![W % 8], m![W / 8, I % ({ Dk<I> })]>;
        type DownScaleVrf<H, I, W, C, Cl> =
            VrfTensor<f32, C, Cl, DownOutSlices<H, I, W>, m![H % ({ Dhb<H, I> }) / 8, H % 8]>;

        fn unpack_x_grp<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
        >(
            device: &mut Device,
            gathered: &GatherXGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        ) -> UnpackedXGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl> {
            // SAFETY: `H % GatherH == (H % GatherH / GuK, H % GuK)` preserves contiguous slice layout.
            let split: DmTensorView<
                '_,
                bf16,
                Chips,
                Cl,
                m![
                    256 / (Hidden / ({ Gh<Hidden, Intermediate> })) / SuperGroup,
                    Hidden / ({ Gh<Hidden, Intermediate> }),
                    Experts % SuperGroup
                ],
                m![
                    Wave,
                    Hidden % ({ Gh<Hidden, Intermediate> }) / ({ Gk<Hidden, Intermediate> }),
                    Hidden % ({ Gk<Hidden, Intermediate> })
                ],
            > = unsafe { gathered.view().reshape() };
            let unpacked: DmTensor<
                bf16,
                Chips,
                Cl,
                m![
                    256 / (Hidden / ({ Gh<Hidden, Intermediate> })) / SuperGroup,
                    Hidden / ({ Gh<Hidden, Intermediate> }),
                    Hidden % ({ Gh<Hidden, Intermediate> }) / ({ Gk<Hidden, Intermediate> })
                ],
                m![Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 16, Experts % SuperGroup, Hidden % 16],
            > = device
                .sub
                .begin(split)
                .fetch::<m![
                    Wave,
                    Hidden % ({ Gh<Hidden, Intermediate> }) / ({ Gk<Hidden, Intermediate> }),
                    Hidden % ({ Gk<Hidden, Intermediate> }) / 16
                ], m![Hidden % 16]>()
                .switch::<m![
                    256 / (Hidden / ({ Gh<Hidden, Intermediate> })) / SuperGroup,
                    Hidden / ({ Gh<Hidden, Intermediate> }),
                    Hidden % ({ Gh<Hidden, Intermediate> }) / ({ Gk<Hidden, Intermediate> })
                ], m![Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 16, Experts % SuperGroup]>(
                    SwitchConfig::InterTranspose {
                        slice1: SuperGroup::SIZE,
                        slice0: 1,
                        time0: BlockedGuK::<Hidden, Intermediate>::SIZE / 16,
                    },
                )
                .collect::<m![Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 16, Experts % SuperGroup], m![Hidden % 16]>()
                .commit_trim::<m![Hidden % 16]>()
                .commit();
            // SAFETY: `(H / GatherH, H % GatherH / GuK) == H / GuK` and the outer replica spans `I / Gb`.
            unsafe { unpacked.reshape() }
        }

        fn quantize_x_grp_into<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
        >(
            device: &mut Device,
            gathered: GatherXGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
            coded: &mut BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        ) -> XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl> {
            let unpacked =
                unpack_x_grp::<Experts, Hidden, Intermediate, Wave, Chips, Cl>(device, &gathered);
            drop(gathered);
            let bx_view = unpacked.view();
            type GuQuant<E, H, I, W> = Quantization<
                m![E % SuperGroup, W, H % ({ Gk<H, I> }) / 8],
                m![E % SuperGroup, W, H % ({ Gk<H, I> }) / 4],
                H,
                m![E % SuperGroup, W],
                GuScaleCopySlices<H, I>,
                m![E % SuperGroup],
                m![W],
            >;
            let mut scales_rep: DmTensor<
                f32,
                Chips,
                Cl,
                GuScaleCopySlices<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave / 2, Wave % 2],
            > = DmTensor::new();
            GuQuant::<Experts, Hidden, Intermediate, Wave>::scales_f32(
                &mut device.main,
                bx_view.clone(),
            )
            .commit_view(scales_rep.view_mut());
            // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
            let scales_s: DmTensorView<
                '_,
                f32,
                Chips,
                Cl,
                GuSlices<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave],
            > = unsafe { scales_rep.view().reshape() };
            let inv_factors: VrfTensor<
                f32,
                Chips,
                Cl,
                GuSlices<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave / 8, Wave % 8],
            > = device
                .sub
                .begin(scales_s)
                .fetch::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                .collect::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts % SuperGroup, Wave / 8, Wave % 8 / 4], m![Wave % 4]>()
                .vector_fp_div_with_mode(BinaryArgMode::Mode10, 1.0_f32)
                .vector_widen_concat::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                .vector_final()
                .to_vrf();
            device
                .main
                .begin(bx_view)
                .fetch::<m![Experts % SuperGroup, Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Experts % SuperGroup, Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Experts % SuperGroup, Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_factors)
                .vector_widen_concat::<m![Experts % SuperGroup, Wave, Hidden % ({ Gk<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit_view(coded.view_mut());
            // SAFETY: Every `GuCopyParts` slice holds the identical scale, matching `GuKept` without DMA.
            unsafe { scales_rep.reshape() }
        }

        fn load_x_f8_trf<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
        >(
            device: &mut Device,
            batch_x_f8_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                Cl,
                GuSlices<Hidden, Intermediate>,
                m![Wave, Hidden % ({ Gk<Hidden, Intermediate> })],
            >,
        ) -> XTrf<Hidden, Intermediate, Wave, Chips, Cl> {
            device
                .sub
                .begin(batch_x_f8_view)
                .fetch::<m![Wave % 8, Wave / 8 / 2, Hidden % ({ Gk<Hidden, Intermediate> }) / 16], m![
                    Wave / 8 % 2,
                    Hidden % 16
                ]>()
                .collect::<m![Wave % 8, Wave / 8 / 2, Hidden % ({ Gk<Hidden, Intermediate> }) / 16], m![
                    Wave / 8 % 2,
                    Hidden % 16
                ]>()
                .to_trf()
        }

        fn load_gu_act_scale_vrf<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
        >(
            device: &mut Device,
            act_scales_view: DmTensorView<
                '_,
                f32,
                Chips,
                Cl,
                GuKept<Hidden, Intermediate>,
                m![Wave],
            >,
        ) -> GuActScaleVrf<Hidden, Intermediate, Wave, Chips, Cl> {
            device
                .sub
                .begin(act_scales_view)
                .fetch::<m![Wave / 8], m![Wave % 8]>()
                .collect::<m![Wave / 8], m![Wave % 8]>()
                .to_vrf()
        }

        fn contract_gu_main<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
            OutEl: M,
        >(
            device: &mut Device,
            gu_codes_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                Cl,
                GuSlices<Hidden, Intermediate>,
                m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                    Intermediate % 8,
                    Hidden % 8
                ],
            >,
            x_trf: &XTrf<Hidden, Intermediate, Wave, Chips, Cl>,
            gu_scale_vrf: &GuScaleVrf<Hidden, Intermediate, Chips, Cl>,
            act_scale_vrf: &GuActScaleVrf<Hidden, Intermediate, Wave, Chips, Cl>,
            out: DmTensorViewMut<'_, bf16, Chips, Cl, GuKept<Hidden, Intermediate>, OutEl>,
        ) {
            let gu_sums = device
                .main
                .begin(gu_codes_view)
                .fetch::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .collect::<m![
                    (
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 8
                    ),
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .contract_outer::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                    Wave / 8
                ], m![Intermediate % 8, Hidden % 8], _, _, _>(x_trf)
                .contract_packet::<m![Intermediate % 8]>()
                .contract_time::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8
                ]>()
                .contract_lane::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8,
                    Intermediate % 8
                ], m![Wave % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<GuKept<Hidden, Intermediate>, m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8,
                    Intermediate % 8
                ]>(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8,
                    Intermediate % 8,
                    Wave % 8 / 4
                ], m![Wave % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gu_scale_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale_vrf)
                .vector_widen_concat::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8,
                    Intermediate % 8
                ], m![Wave % 8]>()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![Wave % 8],
                m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Wave / 8,
                    Intermediate % 8 / 4,
                    Wave % 8
                ],
                m![Intermediate % 4],
                _,
                _,
            >(gu_sums, out);
        }

        fn load_mid_trf<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
        >(
            device: &mut Device,
            mid_local_view: DmTensorView<
                '_,
                bf16,
                Chips,
                Cl,
                DownSlices<Hidden, Intermediate>,
                m![Intermediate % ({ Dk<Intermediate> }) / 16, Wave, Intermediate % 16],
            >,
        ) -> MidTrf<Hidden, Intermediate, Wave, Chips, Cl> {
            device
                .sub
                .begin(mid_local_view)
                .fetch::<m![Wave % 8, Wave / 8, Intermediate % ({ Dk<Intermediate> }) / 16], m![
                    Intermediate % 16
                ]>()
                .collect::<m![Wave % 8, Wave / 8, Intermediate % ({ Dk<Intermediate> }) / 16], m![
                    Intermediate % 16
                ]>()
                .to_trf()
        }

        fn contract_down_scaled_main<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
            OutEl: M,
        >(
            device: &mut Device,
            down_codes_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                Cl,
                DownSlices<Hidden, Intermediate>,
                m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % ({ Dk<Intermediate> }) / 4,
                    Hidden % 8,
                    Intermediate % 4
                ],
            >,
            mid_trf: &MidTrf<Hidden, Intermediate, Wave, Chips, Cl>,
            down_scale_vrf: &DownScaleVrf<Hidden, Intermediate, Wave, Chips, Cl>,
            out: DmTensorViewMut<
                '_,
                bf16,
                Chips,
                Cl,
                DownOutSlices<Hidden, Intermediate, Wave>,
                OutEl,
            >,
        ) {
            let down_sums = device
                .main
                .begin(down_codes_view)
                .fetch::<m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % ({ Dk<Intermediate> }) / 4,
                    Hidden % 8 / 4
                ], m![Hidden % 4, Intermediate % 4]>()
                .fetch_table_lookup::<bf16>()
                .collect::<m![
                    (Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Intermediate % ({ Dk<Intermediate> }) / 4),
                    Hidden % 8 / 4
                ], m![Hidden % 4, Intermediate % 4]>()
                .contract_outer::<m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % ({ Dk<Intermediate> }) / 4,
                    Wave / 8
                ], m![Hidden % 8, Intermediate % 4], _, _, _>(mid_trf)
                .contract_packet::<m![Hidden % 8]>()
                .contract_time::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Wave / 8]>()
                .contract_lane::<m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Wave / 8,
                    Hidden % 8
                ], m![Wave % 8]>(LaneMode::Interleaved)
                .vector_init()
                .vector_inter_slice_reduce::<
                    DownOutSlices<Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8, Wave % 8 / 4],
                    m![Wave % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), down_scale_vrf)
                .vector_widen_concat::<
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                    m![Wave % 8],
                >()
                .vector_final();
            Rounded::tail::<
                _,
                _,
                _,
                _,
                m![Wave % 8],
                m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 4, Wave % 8],
                m![Hidden % 4],
                _,
                _,
            >(down_sums, out);
        }

        type MidStagedGrpHbm<E, H, I, W, C, Cl> = HbmTensor<
            bf16,
            C,
            m![
                { Cl },
                I / ({ Gb<H, I> }),
                I % ({ Gb<H, I> }) / 16,
                E % SuperGroup,
                W,
                I % 16
            ],
        >;

        fn stage_mid_to_hbm_into<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M + Count,
        >(
            device: &mut Device,
            mid: MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
            dst: &mut MidStagedGrpHbm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        ) {
            mid.view().to_hbm_view(&mut device.tdma, dst.view_mut());
            drop(mid);
        }

        fn load_mid_from_hbm<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M + Count,
        >(
            device: &mut Device,
            staged: &MidStagedGrpHbm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        ) -> MidLocalGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl> {
            // SAFETY: `(I / Gb, I % Gb / 16) == (I / DownK, I % DownK / 16)`.
            let packed: HbmTensorView<
                '_,
                bf16,
                Chips,
                m![
                    { Cl },
                    Intermediate / ({ Dk<Intermediate> }),
                    Intermediate % ({ Dk<Intermediate> }) / 16,
                    Experts % SuperGroup,
                    Wave,
                    Intermediate % 16
                ],
            > = unsafe { staged.view().reshape() };
            packed.to_dm(&mut device.tdma)
        }

        fn mid_dm_local<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            Cl: M,
            HbmCl: M,
        >(
            device: &mut Device,
            mid_kept: MidDm<Hidden, Intermediate, Wave, Chips, Cl>,
        ) -> MidLocalDm<Hidden, Intermediate, Wave, Chips, Cl> {
            if const {
                BlockedGuBlock::<Hidden, Intermediate>::SIZE == BlockedDownK::<Intermediate>::SIZE
            } {
                // SAFETY: `Gb == Dk` makes `GuKept == DownKept` and `I % Gb == I % Dk`.
                let src: DmTensor<
                    bf16,
                    Chips,
                    Cl,
                    DownKept<Intermediate>,
                    m![Intermediate % ({ Dk<Intermediate> }) / 16, Wave, Intermediate % 16],
                > = unsafe { mid_kept.reshape() };
                src.to_dm(&mut device.tdma)
            } else {
                let mid_staged: HbmTensor<
                    bf16,
                    Chips,
                    m![
                        { HbmCl },
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Wave,
                        Intermediate % 16
                    ],
                > = mid_kept.to_hbm(&mut device.tdma);
                drop(mid_kept);
                // SAFETY: `(I / Gb, I % Gb / 16) == (I / DownK, I % DownK / 16)`.
                let mid_packed: HbmTensorView<
                    '_,
                    bf16,
                    Chips,
                    m![
                        { HbmCl },
                        Intermediate / ({ Dk<Intermediate> }),
                        Intermediate % ({ Dk<Intermediate> }) / 16,
                        Wave,
                        Intermediate % 16
                    ],
                > = unsafe { mid_staged.view().reshape() };
                mid_packed.to_dm(&mut device.tdma)
            }
        }

        let live_rows = if let Some(live_hbm) = live {
            live_hbm.extent::<m![Rows]>()
        } else {
            Rows::SIZE
        };

        // Bypass O(log R) compaction, zero_slot_out, and combine_topk for small live batches.
        if live_rows <= DirectSmallCap::SIZE {
            type PairCl = m![ClusterHalf];
            type DirectGuScaleDm<H, I, C, Cl> =
                DmTensor<f32, C, Cl, GuKept<H, I>, m![I % ({ Gb<H, I> }) / 16, Term, I % 16]>;
            type DirectDownScaleDm<H, I, C, Cl> =
                DmTensor<f32, C, Cl, DownOutSlices<H, I, DirectDownWave>, m![H % ({ Dhb<H, I> })]>;
            type DirectQuant<H, I> = Quantization<
                m![DirectGuWave, H % ({ Gk<H, I> }) / 8],
                m![DirectGuWave, H % ({ Gk<H, I> }) / 4],
                H,
                m![DirectGuWave],
                GuScaleCopySlices<H, I>,
                m![1],
                m![DirectGuWave],
            >;

            let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
            if live_rows == 0 {
                return output;
            }
            let first_local = self
                .local_ids
                .borrow()
                .view()
                .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(0)
                .to_spm(&mut device.tdma) as usize;

            let x_seed: BatchXDm<Hidden, Intermediate, DirectGuWave, Chips, PairCl> =
                DmTensor::new();
            let mut x_buf: BatchXDm<Hidden, Intermediate, DirectGuWave, Chips, PairCl> = device
                .main
                .begin(x_seed.view())
                .fetch::<m![DirectGuWave, Hidden % ({ Gk<Hidden, Intermediate> }) / 16], m![
                    Hidden % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![DirectGuWave, Hidden % ({ Gk<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(x_seed);

            let acc_seed: DmTensor<
                f32,
                Chips,
                PairCl,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = DmTensor::new();
            let mut acc_pair: DmTensor<
                f32,
                Chips,
                PairCl,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = device
                .main
                .begin(acc_seed.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(acc_seed);
            let acc_s0_seed: DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = DmTensor::new();
            let mut acc_s0: DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = device
                .main
                .begin(acc_s0_seed.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(acc_s0_seed);

            let mut gu_pair: GuCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
            let mut down_pair: DownCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
            let mut gu_s_pair: DirectGuScaleDm<Hidden, Intermediate, Chips, PairCl> =
                DmTensor::new();
            let mut down_s_pair: DirectDownScaleDm<Hidden, Intermediate, Chips, PairCl> =
                DmTensor::new();
            let mut gu_out_pair: GuOutDm<Hidden, Intermediate, DirectGuWave, Chips, PairCl> =
                DmTensor::new();
            let mut down_out_pair: DownOutDm<Hidden, Intermediate, DirectDownWave, Chips, PairCl> =
                DmTensor::new();
            let mut x_f8_pair: BatchXF8Dm<Hidden, Intermediate, DirectGuWave, Chips, PairCl> =
                DmTensor::new();
            let mut xs_rep_pair: DmTensor<
                f32,
                Chips,
                PairCl,
                GuScaleCopySlices<Hidden, Intermediate>,
                m![1, DirectGuWave / 2, DirectGuWave % 2],
            > = DmTensor::new();
            let mut mid_kept_pair: MidDm<Hidden, Intermediate, DirectDownWave, Chips, PairCl> =
                DmTensor::new();

            let load_direct_cl = |device: &mut Device,
                                  cl_idx: usize,
                                  e: usize,
                                  gu_dst: &mut GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                                  down_dst: &mut DownCodesDm<
                Hidden,
                Intermediate,
                Chips,
                PairCl,
            >,
                                  gu_s_dst: &mut DirectGuScaleDm<
                Hidden,
                Intermediate,
                Chips,
                PairCl,
            >,
                                  down_s_dst: &mut DirectDownScaleDm<
                Hidden,
                Intermediate,
                Chips,
                PairCl,
            >| {
                let e_pair = e / PairGroup::SIZE;
                let e_cl = (e % PairGroup::SIZE) / SuperGroup::SIZE;
                let e_sub = e % SuperGroup::SIZE;
                gu_codes_all
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Hidden / ({ Gk<Hidden, Intermediate> }),
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(e_pair)
                    .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Hidden / ({ Gk<Hidden, Intermediate> }),
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(e_cl)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Hidden / ({ Gk<Hidden, Intermediate> }),
                        Experts % SuperGroup = 1 # SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(e_sub)
                    .to_dm_view(
                        &mut device.tdma,
                        gu_dst.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(cl_idx),
                    );
                gu_scales_all
                    .view()
                    .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Experts / PairGroup,
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16
                    ]>(e_cl)
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16
                    ]>(e_pair)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % SuperGroup = 1 # SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16
                    ]>(e_sub)
                    .to_dm_view(
                        &mut device.tdma,
                        gu_s_dst.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(cl_idx),
                    );
                down_codes_all
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate / ({ Dk<Intermediate> }),
                        Experts % SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % ({ Dk<Intermediate> }) / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(e_pair)
                    .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate / ({ Dk<Intermediate> }),
                        Experts % SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % ({ Dk<Intermediate> }) / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(e_cl)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate / ({ Dk<Intermediate> }),
                        Experts % SuperGroup = 1 # SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % ({ Dk<Intermediate> }) / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(e_sub)
                    .to_dm_view(
                        &mut device.tdma,
                        down_dst.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(cl_idx),
                    );
                down_scales_all
                    .view()
                    .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Experts % SuperGroup,
                        Experts / PairGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>(e_cl)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Experts % SuperGroup = 1 # SuperGroup,
                        Experts / PairGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>(e_sub)
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts % PairGroup / SuperGroup = 1 # 2,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Experts % SuperGroup = 1 # SuperGroup,
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>(e_pair)
                    .to_dm_view(
                        &mut device.tdma,
                        down_s_dst.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(cl_idx),
                    );
            };

            let acc_both = |device: &mut Device,
                            r: usize,
                            k0: usize,
                            k1: usize,
                            down_out_buf: &DownOutDm<
                Hidden,
                Intermediate,
                DirectDownWave,
                Chips,
                PairCl,
            >,
                            acc_pair: &mut DmTensor<
                f32,
                Chips,
                PairCl,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            >| {
                let mut w_dm_raw: DmTensor<f32, Chips, PairCl, m![256], m![1 # 2]> =
                    DmTensor::new();
                routes
                    .weights
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k0)
                    .to_dm_view(
                        &mut device.tdma,
                        w_dm_raw.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(0),
                    );
                routes
                    .weights
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k1)
                    .to_dm_view(
                        &mut device.tdma,
                        w_dm_raw.view_mut().cluster_tile::<m![ClusterHalf], 1, m![
                            ClusterHalf = 1 #{!} ClusterHalf
                        ]>(1),
                    );
                // SAFETY: Broadcast weight scalars cover every `DownOutSlices` slice on both clusters.
                let w_view: DmTensorView<
                    '_,
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![1 # 2],
                > = unsafe { w_dm_raw.view().reshape() };
                let w_vrf: VrfTensor<
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![1 # 8],
                > = device
                    .sub
                    .begin(w_view)
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let acc_row_r = acc_pair.view().tile::<m![DirectSmallCap], 1, m![
                    DirectSmallCap = 1 # DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> })
                ]>(r);
                let acc_vrf: VrfTensor<
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(acc_row_r)
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let down_row = down_out_buf.view().tile::<m![DirectDownWave % 8], 1, m![
                    DirectDownWave % 8 = 1 # 8,
                    Hidden % ({ Dhb<Hidden, Intermediate> })
                ]>(0);
                device
                        .main
                        .begin(down_row)
                        .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 16], m![Hidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 4], m![
                            Hidden % 4
                        ]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                        .vector_fp_binary(FpBinaryOp::AddF, &acc_vrf)
                        .vector_widen_concat::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                            Hidden % 8
                        ]>()
                        .vector_final()
                        .commit_trim::<m![Hidden % 8]>()
                        .commit_view(acc_pair.view_mut().tile::<m![DirectSmallCap], 1, m![
                            DirectSmallCap = 1 #{!} DirectSmallCap,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(r));
            };

            let acc_single = |device: &mut Device,
                              r: usize,
                              k: usize,
                              down_out_buf: &DownOutDm<
                Hidden,
                Intermediate,
                DirectDownWave,
                Chips,
                PairCl,
            >,
                              acc_s0: &mut DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            >| {
                // SAFETY: Cluster 0 of `PairCl` has identical physical layout to `Cluster (1 # 2)`.
                let single_row: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![
                        DirectDownWave % 8 = 1 # 8,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ],
                > = unsafe {
                    down_out_buf
                        .view()
                        .cluster_tile::<m![ClusterHalf], 1, m![ClusterHalf = 1 # ClusterHalf]>(0)
                        .tile::<m![DirectDownWave % 8], 1, m![
                            DirectDownWave % 8 = 1 # 8,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(0)
                        .reshape()
                };
                let w_dm_raw: DmTensor<f32, Chips, Cluster, m![256], m![1 # 2]> = routes
                    .weights
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                    .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k)
                    .to_dm(&mut device.tdma);
                // SAFETY: Broadcast weight scalar covers every `DownOutSlices` slice on cluster 0.
                let w_view: DmTensorView<
                    '_,
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![1 # 2],
                > = unsafe { w_dm_raw.view().reshape() };
                let w_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![1 # 8],
                > = device
                    .sub
                    .begin(w_view)
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let acc_row_r = acc_s0.view().tile::<m![DirectSmallCap], 1, m![
                    DirectSmallCap = 1 # DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> })
                ]>(r);
                let acc_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(acc_row_r)
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                device
                        .main
                        .begin(single_row)
                        .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 16], m![Hidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 4], m![
                            Hidden % 4
                        ]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                        .vector_fp_binary(FpBinaryOp::AddF, &acc_vrf)
                        .vector_widen_concat::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                            Hidden % 8
                        ]>()
                        .vector_final()
                        .commit_trim::<m![Hidden % 8]>()
                        .commit_view(acc_s0.view_mut().tile::<m![DirectSmallCap], 1, m![
                            DirectSmallCap = 1 #{!} DirectSmallCap,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(r));
            };

            let eval_direct_pair = |device: &mut Device,
                                    gu_buf: &GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                                    down_buf: &DownCodesDm<Hidden, Intermediate, Chips, PairCl>,
                                    gu_s_buf: &DirectGuScaleDm<
                Hidden,
                Intermediate,
                Chips,
                PairCl,
            >,
                                    down_s_buf: &DirectDownScaleDm<
                Hidden,
                Intermediate,
                Chips,
                PairCl,
            >,
                                    x_f8_buf: &BatchXF8Dm<
                Hidden,
                Intermediate,
                DirectGuWave,
                Chips,
                PairCl,
            >,
                                    xs_kept: DmTensorView<
                '_,
                f32,
                Chips,
                PairCl,
                GuKept<Hidden, Intermediate>,
                m![DirectGuWave],
            >,
                                    gu_out_buf: &mut GuOutDm<
                Hidden,
                Intermediate,
                DirectGuWave,
                Chips,
                PairCl,
            >,
                                    down_out_buf: &mut DownOutDm<
                Hidden,
                Intermediate,
                DirectDownWave,
                Chips,
                PairCl,
            >,
                                    mid_kept: &mut MidDm<
                Hidden,
                Intermediate,
                DirectDownWave,
                Chips,
                PairCl,
            >| {
                let s_vrf: GuScaleVrf<Hidden, Intermediate, Chips, PairCl> = device
                    .sub
                    .begin(gu_s_buf.view())
                    .fetch::<m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8
                    ], m![Intermediate % 8]>()
                    .collect::<m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8
                    ], m![Intermediate % 8]>()
                    .to_vrf();
                let x_trf = load_x_f8_trf::<Hidden, Intermediate, DirectGuWave, Chips, PairCl>(
                    device,
                    x_f8_buf.view(),
                );
                let a_vrf =
                    load_gu_act_scale_vrf::<Hidden, Intermediate, DirectGuWave, Chips, PairCl>(
                        device, xs_kept,
                    );
                contract_gu_main::<Hidden, Intermediate, DirectGuWave, Chips, PairCl, _>(
                    device,
                    gu_buf.view(),
                    &x_trf,
                    &s_vrf,
                    &a_vrf,
                    gu_out_buf.view_mut(),
                );

                // SAFETY: `DirectGuWave (16) == (2, DirectDownWave (8))`; row 0 is in half 0.
                let gu_out_low = unsafe {
                    gu_out_buf
                        .view()
                        .reshape::<Chips, PairCl, GuKept<Hidden, Intermediate>, m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            ClusterHalf,
                            DirectDownWave,
                            Intermediate % 16
                        ]>()
                }
                .tile::<m![ClusterHalf], 1, m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    ClusterHalf = 1 # ClusterHalf,
                    DirectDownWave,
                    Intermediate % 16
                ]>(0);

                let up_vrf: VrfTensor<
                    f32,
                    Chips,
                    PairCl,
                    GuKept<Hidden, Intermediate>,
                    m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        DirectDownWave,
                        Intermediate % 16 / 8,
                        Intermediate % 8
                    ],
                > = device
                    .sub
                    .begin(gu_out_low.clone().tile::<m![Term], 1, m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term = 1 # 2,
                        ClusterHalf = 1 # ClusterHalf,
                        DirectDownWave,
                        Intermediate % 16
                    ]>(1))
                    .fetch::<m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        DirectDownWave
                    ], m![Intermediate % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        DirectDownWave,
                        Intermediate % 16 / 8
                    ], m![Intermediate % 8]>()
                    .to_vrf();
                let mid_local_in: MidDm<Hidden, Intermediate, DirectDownWave, Chips, PairCl> =
                    device
                        .main
                        .begin(gu_out_low.tile::<m![Term], 1, m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term = 1 # 2,
                            ClusterHalf = 1 # ClusterHalf,
                            DirectDownWave,
                            Intermediate % 16
                        ]>(0))
                        .fetch::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            DirectDownWave
                        ], m![Intermediate % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            DirectDownWave,
                            Intermediate % 16 / 8
                        ], m![Intermediate % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            DirectDownWave,
                            Intermediate % 16 / 4
                        ], m![Intermediate % 4]>()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            DirectDownWave,
                            Intermediate % 16 / 8
                        ], m![Intermediate % 8]>()
                        .vector_final()
                        .cast::<bf16, m![Intermediate % 8 # 16]>()
                        .commit_trim::<m![Intermediate % 8]>()
                        .commit();
                let _ = mid_kept;
                let mid_local =
                    mid_dm_local::<Hidden, Intermediate, DirectDownWave, Chips, PairCl, PairCl>(
                        device,
                        mid_local_in,
                    );

                let down_scale_tail_vrf: DownScaleVrf<
                    Hidden,
                    Intermediate,
                    DirectDownWave,
                    Chips,
                    PairCl,
                > = device
                    .sub
                    .begin(down_s_buf.view())
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let mid_trf = load_mid_trf::<Hidden, Intermediate, DirectDownWave, Chips, PairCl>(
                    device,
                    mid_local.view(),
                );
                contract_down_scaled_main::<Hidden, Intermediate, DirectDownWave, Chips, PairCl, _>(
                    device,
                    down_buf.view(),
                    &mid_trf,
                    &down_scale_tail_vrf,
                    down_out_buf.view_mut(),
                );
            };

            for r in 0..live_rows {
                x.view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Hidden]>(r)
                    .to_dm_view(
                        &mut device.tdma,
                        x_buf.view_mut().tile::<m![DirectGuWave], 1, m![
                            DirectGuWave = 1 #{!} DirectGuWave,
                            Hidden % ({ Gk<Hidden, Intermediate> })
                        ]>(0),
                    );
                // SAFETY: Each `I / Gb` block replica holds identical rows on both clusters.
                let bx_one: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    PairCl,
                    GuSlices<Hidden, Intermediate>,
                    m![DirectGuWave, Hidden % ({ Gk<Hidden, Intermediate> })],
                > = unsafe { x_buf.view().reshape() };
                DirectQuant::<Hidden, Intermediate>::scales_f32(&mut device.main, bx_one.clone())
                    .commit_view(xs_rep_pair.view_mut());
                // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
                let xs_s: DmTensorView<
                    '_,
                    f32,
                    Chips,
                    PairCl,
                    GuSlices<Hidden, Intermediate>,
                    m![DirectGuWave],
                > = unsafe { xs_rep_pair.view().reshape() };
                let x_fac: VrfTensor<
                    f32,
                    Chips,
                    PairCl,
                    GuSlices<Hidden, Intermediate>,
                    m![DirectGuWave / 8, DirectGuWave % 8],
                > = device
                    .sub
                    .begin(xs_s)
                    .fetch::<m![DirectGuWave / 8], m![DirectGuWave % 8]>()
                    .collect::<m![DirectGuWave / 8], m![DirectGuWave % 8]>()
                    .to_vrf();
                DirectQuant::<Hidden, Intermediate>::rows(&mut device.main, bx_one, &x_fac)
                    .commit_view(x_f8_pair.view_mut());
                // SAFETY: Every `GuCopyParts` slice holds the identical scale, matching `GuKept`.
                let xs_kept: DmTensorView<
                    '_,
                    f32,
                    Chips,
                    PairCl,
                    GuKept<Hidden, Intermediate>,
                    m![DirectGuWave],
                > = unsafe { xs_rep_pair.view().reshape() };

                for pair_k in 0..(TopK::SIZE / 2) {
                    let k0 = 2 * pair_k;
                    let k1 = k0 + 1;
                    let global_e0 = routes
                        .indices
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                        .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k0)
                        .to_spm(&mut device.tdma) as usize;
                    let global_e1 = routes
                        .indices
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                        .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k1)
                        .to_spm(&mut device.tdma) as usize;
                    let hit0 = global_e0 >= first_local && global_e0 < first_local + Experts::SIZE;
                    let hit1 = global_e1 >= first_local && global_e1 < first_local + Experts::SIZE;
                    if hit0 && hit1 {
                        load_direct_cl(
                            device,
                            0,
                            global_e0 - first_local,
                            &mut gu_pair,
                            &mut down_pair,
                            &mut gu_s_pair,
                            &mut down_s_pair,
                        );
                        load_direct_cl(
                            device,
                            1,
                            global_e1 - first_local,
                            &mut gu_pair,
                            &mut down_pair,
                            &mut gu_s_pair,
                            &mut down_s_pair,
                        );
                        eval_direct_pair(
                            device,
                            &gu_pair,
                            &down_pair,
                            &gu_s_pair,
                            &down_s_pair,
                            &x_f8_pair,
                            xs_kept.clone(),
                            &mut gu_out_pair,
                            &mut down_out_pair,
                            &mut mid_kept_pair,
                        );
                        acc_both(device, r, k0, k1, &down_out_pair, &mut acc_pair);
                    } else if hit0 {
                        load_direct_cl(
                            device,
                            0,
                            global_e0 - first_local,
                            &mut gu_pair,
                            &mut down_pair,
                            &mut gu_s_pair,
                            &mut down_s_pair,
                        );
                        eval_direct_pair(
                            device,
                            &gu_pair,
                            &down_pair,
                            &gu_s_pair,
                            &down_s_pair,
                            &x_f8_pair,
                            xs_kept.clone(),
                            &mut gu_out_pair,
                            &mut down_out_pair,
                            &mut mid_kept_pair,
                        );
                        acc_single(device, r, k0, &down_out_pair, &mut acc_s0);
                    } else if hit1 {
                        load_direct_cl(
                            device,
                            0,
                            global_e1 - first_local,
                            &mut gu_pair,
                            &mut down_pair,
                            &mut gu_s_pair,
                            &mut down_s_pair,
                        );
                        eval_direct_pair(
                            device,
                            &gu_pair,
                            &down_pair,
                            &gu_s_pair,
                            &down_s_pair,
                            &x_f8_pair,
                            xs_kept.clone(),
                            &mut gu_out_pair,
                            &mut down_out_pair,
                            &mut mid_kept_pair,
                        );
                        acc_single(device, r, k1, &down_out_pair, &mut acc_s0);
                    }
                }
                if const { !TopK::SIZE.is_multiple_of(2) } {
                    let k_last = TopK::SIZE - 1;
                    let global_e = routes
                        .indices
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(r)
                        .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k_last)
                        .to_spm(&mut device.tdma) as usize;
                    if global_e >= first_local && global_e < first_local + Experts::SIZE {
                        load_direct_cl(
                            device,
                            0,
                            global_e - first_local,
                            &mut gu_pair,
                            &mut down_pair,
                            &mut gu_s_pair,
                            &mut down_s_pair,
                        );
                        eval_direct_pair(
                            device,
                            &gu_pair,
                            &down_pair,
                            &gu_s_pair,
                            &down_s_pair,
                            &x_f8_pair,
                            xs_kept.clone(),
                            &mut gu_out_pair,
                            &mut down_out_pair,
                            &mut mid_kept_pair,
                        );
                        acc_single(device, r, k_last, &down_out_pair, &mut acc_s0);
                    }
                }
            }

            if live_rows <= DirectTinyCap::SIZE {
                // SAFETY: `DirectSmallCap (16) == (4, DirectTinyCap (4))`; tile 0 covers rows `0..4`.
                let acc_pair_tiny = unsafe {
                    acc_pair.view().reshape::<Chips, PairCl, DownOutSlices<
                        Hidden,
                        Intermediate,
                        DirectDownWave,
                    >, m![
                        DirectSmallCap / DirectTinyCap,
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>()
                }
                .tile::<m![DirectSmallCap / DirectTinyCap], 1, m![
                    DirectSmallCap / DirectTinyCap = 1 # (DirectSmallCap / DirectTinyCap),
                    DirectTinyCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> })
                ]>(0);
                let mut acc_hbm: HbmTensor<f32, Chips, m![ClusterHalf, DirectTinyCap, Hidden]> =
                    HbmTensor::new();
                acc_pair_tiny.to_hbm_view(&mut device.tdma, acc_hbm.view_mut());
                let acc_c0: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = acc_hbm
                    .view()
                    .tile::<m![ClusterHalf], 1, m![
                        ClusterHalf = 1 # ClusterHalf,
                        DirectTinyCap,
                        Hidden
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let acc_c1: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = acc_hbm
                    .view()
                    .tile::<m![ClusterHalf], 1, m![
                        ClusterHalf = 1 # ClusterHalf,
                        DirectTinyCap,
                        Hidden
                    ]>(1)
                    .to_dm(&mut device.tdma);
                let c1_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(acc_c1.view())
                    .fetch::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .collect::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .to_vrf();
                let acc_01: DmTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = device
                    .main
                    .begin(acc_c0.view())
                    .fetch::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .collect::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &c1_vrf)
                    .vector_widen_concat::<m![
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                drop(c1_vrf);
                // SAFETY: `DirectSmallCap (16) == (4, DirectTinyCap (4))`; tile 0 covers rows `0..4`.
                let acc_s0_tiny = unsafe {
                    acc_s0.view().reshape::<Chips, Cluster, DownOutSlices<
                        Hidden,
                        Intermediate,
                        DirectDownWave,
                    >, m![
                        DirectSmallCap / DirectTinyCap,
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>()
                }
                .tile::<m![DirectSmallCap / DirectTinyCap], 1, m![
                    DirectSmallCap / DirectTinyCap = 1 # (DirectSmallCap / DirectTinyCap),
                    DirectTinyCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> })
                ]>(0);
                let s0_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(acc_s0_tiny)
                    .fetch::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .collect::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .to_vrf();
                let merged_bf16: DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                    m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = device
                    .main
                    .begin(acc_01.view())
                    .fetch::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .collect::<m![DirectTinyCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                        Hidden % 8
                    ]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::AddF, &s0_vrf)
                    .vector_widen_concat::<m![
                        DirectTinyCap,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                // SAFETY: Padded outer `DirectTinyCap # Rows` writes the first `4` rows contiguously.
                merged_bf16.view().to_hbm_view(&mut device.tdma, unsafe {
                    output
                        .view_mut()
                        .reshape::<Chips, m![DirectTinyCap # Rows, Hidden]>()
                });
                return output;
            }

            let acc_hbm: HbmTensor<f32, Chips, m![ClusterHalf, DirectSmallCap, Hidden]> =
                acc_pair.to_hbm(&mut device.tdma);
            let acc_c0: DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = acc_hbm
                .view()
                .tile::<m![ClusterHalf], 1, m![
                    ClusterHalf = 1 # ClusterHalf,
                    DirectSmallCap,
                    Hidden
                ]>(0)
                .to_dm(&mut device.tdma);
            let acc_c1: DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = acc_hbm
                .view()
                .tile::<m![ClusterHalf], 1, m![
                    ClusterHalf = 1 # ClusterHalf,
                    DirectSmallCap,
                    Hidden
                ]>(1)
                .to_dm(&mut device.tdma);
            let c1_vrf: VrfTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
            > = device
                .sub
                .begin(acc_c1.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .to_vrf();
            let acc_01: DmTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = device
                .main
                .begin(acc_c0.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &c1_vrf)
                .vector_widen_concat::<m![
                    DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                ], m![Hidden % 8]>()
                .vector_final()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            drop(c1_vrf);
            let s0_vrf: VrfTensor<
                f32,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
            > = device
                .sub
                .begin(acc_s0.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .to_vrf();
            let merged_bf16: DmTensor<
                bf16,
                Chips,
                Cluster,
                DownOutSlices<Hidden, Intermediate, DirectDownWave>,
                m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = device
                .main
                .begin(acc_01.view())
                .fetch::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .collect::<m![DirectSmallCap, Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                    Hidden % 8
                ]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![
                    DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::AddF, &s0_vrf)
                .vector_widen_concat::<m![
                    DirectSmallCap,
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                ], m![Hidden % 8]>()
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit();
            // SAFETY: Padded outer `DirectSmallCap # Rows` writes the first `DirectSmallCap` rows contiguously.
            merged_bf16.view().to_hbm_view(&mut device.tdma, unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![DirectSmallCap # Rows, Hidden]>()
            });
            return output;
        }

        let (mut keys, ranks_dm) = build_keys_packed::<Rows, Experts, TopK, Chips>(
            device,
            &routes.indices,
            self.local_ids.borrow(),
            self.row_ranks.borrow(),
        );
        if let Some(live_hbm) = live
            && live_rows < Rows::SIZE
        {
            let live_bc: DmTensor<i32, Chips, Cluster, m![256], m![1 # 8]> =
                live_hbm.to_dm(&mut device.tdma);
            // SAFETY: `m![256]` broadcasts `live` across all slices, covering `Experts # 256`.
            let live_dm: DmTensor<i32, Chips, Cluster, m![Experts # 256], m![1 # 8]> =
                unsafe { live_bc.reshape() };
            let live_vrf: VrfTensor<i32, Chips, Cluster, m![Experts # 256], m![1 # 8]> = device
                .sub
                .begin(live_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let iota_live: ExpertPacked<i32, Experts, Rows, Chips> = device
                .main
                .begin(ranks_dm.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::LogicRightShift, 8)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    const { (Rows::SIZE - 1) as i32 },
                )
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
            let row_diff: ExpertPacked<i32, Experts, Rows, Chips> = device
                .main
                .begin(iota_live.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxp, &live_vrf)
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
            let keys_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
                .sub
                .begin(keys.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .to_vrf();
            keys = device
                .main
                .begin(row_diff.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &keys_vrf),
                )
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
        }
        let (src_row_dm, scatter_dm, waves_pair) =
            compact_keys_to_waves::<Rows, Hidden, Experts, TopK, Wave, Chips>(
                device, &keys, &ranks_dm,
            );
        let (max_waves_hbm, min_waves_hbm, num_active_hbm) =
            wave_stats::<Experts, Chips>(device, &waves_pair);

        let mut slot_out = HbmTensor::<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>::new();
        // EP4 chips only write local experts' slots; zero live pairs with 256-B aligned bursts.
        if const { Chips::SIZE > 1 } {
            let raw_seed: DmTensor<
                bf16,
                Chips,
                m![ClusterHalf],
                m![ZeroSlices],
                m![ZeroPair, TopK, { Zse<Hidden> }],
            > = DmTensor::new();
            let zero_pair: DmTensor<
                bf16,
                Chips,
                m![ClusterHalf],
                m![ZeroSlices],
                m![ZeroPair, TopK, { Zse<Hidden> }],
            > = device
                .main
                .begin(raw_seed.view())
                .fetch::<m![ZeroPair, TopK, ({ Zse<Hidden> }) / 16], m![({ Zse<Hidden> }) % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![ZeroPair, TopK, ({ Zse<Hidden> }) / 8], m![({ Zse<Hidden> }) % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpF32::BitAnd, 0.0_f32)
                .vector_final()
                .cast::<bf16, m![({ Zse<Hidden> }) % 8 # 16]>()
                .commit_trim::<m![({ Zse<Hidden> }) % 8]>()
                .commit();
            drop(raw_seed);
            let live_pairs = live_rows
                .div_ceil(CombineRows::SIZE * ZeroPair::SIZE)
                .clamp(1, PaddedBlocks::<Rows>::SIZE / ZeroPair::SIZE);
            for pair in 0..live_pairs {
                // SAFETY: `ZeroPair * ClusterHalf * ZeroSlices * Zse == 2 * CombineRows * Hidden`.
                let dst = unsafe {
                    slot_out.view_mut().reshape::<Chips, m![
                        { Pb<Rows> } / ZeroPair,
                        ClusterHalf,
                        ZeroSlices,
                        ZeroPair,
                        TopK,
                        { Zse<Hidden> }
                    ]>()
                }
                .tile::<m![{ Pb<Rows> } / ZeroPair], 1, m![
                    { Pb<Rows> } / ZeroPair = 1 #{!} ({ Pb<Rows> } / ZeroPair),
                    ClusterHalf,
                    ZeroSlices,
                    ZeroPair,
                    TopK,
                    { Zse<Hidden> }
                ]>(pair);
                zero_pair.view().to_hbm_view(&mut device.tdma, dst);
            }
        }

        let min_waves_val = min_waves_hbm.view().to_spm(&mut device.tdma) as usize;
        let max_waves_val = max_waves_hbm.view().to_spm(&mut device.tdma) as usize;
        let num_active_val = num_active_hbm.view().to_spm(&mut device.tdma) as usize;

        if max_waves_val == 1 && (min_waves_val == 1 || num_active_val >= Experts::SIZE / 2) {
            let gu_scales_grp: DmTensor<
                f32,
                Chips,
                ExpCluster<Experts>,
                GuKept<Hidden, Intermediate>,
                m![
                    Experts / PairGroup,
                    Experts % SuperGroup,
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16
                ],
            > = gu_scales_all.to_dm(&mut device.tdma);

            let down_scales_grp: DmTensor<
                f32,
                Chips,
                ExpCluster<Experts>,
                DownOutGrpSlices<Experts, Hidden, Intermediate>,
                m![Experts / PairGroup, Hidden % ({ Dhb<Hidden, Intermediate> })],
            > = down_scales_all.to_dm(&mut device.tdma);

            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            let src_row_w0_view = unsafe {
                src_row_dm
                    .view()
                    .reshape::<Chips, Cluster, m![Experts # 256], m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                Wave
            ]>(0);
            let gather_w0: HbmTensor<i32, Chips, m![Experts, Wave]> = device
                .main
                .begin(src_row_w0_view)
                .fetch::<m![Wave / 8], m![Wave % 8]>()
                .collect::<m![Wave / 8], m![Wave % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(
                    FxpBinaryOp::MulInt,
                    const { (Hidden::SIZE * size_of::<bf16>()) as i32 },
                )
                .vector_final()
                .commit_trim::<m![Wave % 8]>()
                .commit::<m![Wave]>()
                .to_hbm(&mut device.tdma);
            let mut scatter_w0 = HbmTensor::<i32, Chips, m![Experts, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                scatter_dm
                    .view()
                    .reshape::<Chips, Cluster, m![Experts # 256], m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                Wave
            ]>(0)
            .unpad::<m![Wave]>()
            .to_hbm_view(&mut device.tdma, scatter_w0.view_mut());
            // SAFETY: `Experts` is a multiple of `PairGroup`.
            let g_waves_grp = unsafe {
                gather_w0.view().reshape::<Chips, m![
                    Experts / PairGroup,
                    Experts % PairGroup / SuperGroup,
                    Experts % SuperGroup,
                    Wave
                ]>()
            };
            // SAFETY: `Experts` is a multiple of `PairGroup`.
            let s_waves_grp = unsafe {
                scatter_w0.view().reshape::<Chips, m![
                    Experts / PairGroup,
                    Experts % PairGroup / SuperGroup,
                    Experts % SuperGroup,
                    Wave
                ]>()
            };

            let load_gu_grp_into = |device: &mut Device,
                                    grp: usize,
                                    dst: &mut GuCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >| {
                gu_codes_all
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Hidden / ({ Gk<Hidden, Intermediate> }),
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(grp)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let load_down_grp_into = |device: &mut Device,
                                      grp: usize,
                                      dst: &mut DownCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >| {
                down_codes_all
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate / ({ Dk<Intermediate> }),
                        Experts % SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % ({ Dk<Intermediate> }) / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(grp)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let stage_g_grp = |device: &mut Device,
                               grp: usize,
                               dst: &mut HbmTensor<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >| {
                g_waves_grp
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Wave
                    ]>(grp)
                    .to_hbm_view(&mut device.tdma, dst.view_mut());
            };

            let stage_s_grp = |device: &mut Device,
                               grp: usize,
                               dst: &mut HbmTensor<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >| {
                s_waves_grp
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Wave
                    ]>(grp)
                    .to_hbm_view(&mut device.tdma, dst.view_mut());
            };

            let gather_grp = |device: &mut Device,
                              g_offs: &HbmTensor<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >|
             -> GatherXGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > {
                x.view()
                    .gather::<m![Rows], m![Hidden]>()
                    .by_byte_offsets::<m![
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Wave
                    ]>(g_offs)
                    .to_dm(&mut device.tdma)
            };

            type DownOutPackedGrpDm<E, H, I, W, C, Cl> = DmTensor<
                bf16,
                C,
                Cl,
                m![
                    H / ({ Sh<H, I> }),
                    W % ({ Sp<H, I> }),
                    E % SuperGroup,
                    1 # ({ Dgi<I> })
                ],
                m![W / ({ Sp<H, I> }), H % ({ Sh<H, I> })],
            >;

            let scatter_grp =
                |device: &mut Device,
                 slot_out: &mut HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
                 s_offs: &HbmTensor<
                    i32,
                    Chips,
                    m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
                >,
                 packed: DownOutPackedGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                >| {
                    slot_out
                        .view_mut()
                        .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                        .by_byte_offsets::<m![
                            Experts % PairGroup / SuperGroup,
                            Experts % SuperGroup,
                            Wave
                        ]>(s_offs.view())
                        .from_dm(&mut device.tdma, packed);
                };

            let run_gu_and_swiglu_grp = |device: &mut Device,
                                         gu_codes: &GuCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >,
                                         batch_x_f8: &BatchXF8GrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            >,
                                         x_scales: DmTensorView<
                '_,
                f32,
                Chips,
                ExpCluster<Experts>,
                GuKept<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave],
            >,
                                         grp: usize|
             -> MidGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > {
                let x_trf: TrfTensor<
                    f8e4m3,
                    Chips,
                    ExpCluster<Experts>,
                    GuSlices<Hidden, Intermediate>,
                    m![Wave % 8],
                    m![
                        Experts % SuperGroup,
                        Wave / 8 / 2,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 16,
                        Wave / 8 % 2,
                        Hidden % 16
                    ],
                > = device
                    .sub
                    .begin(batch_x_f8.view())
                    .fetch::<m![
                        Wave % 8,
                        Experts % SuperGroup,
                        Wave / 8 / 2,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 16
                    ], m![Wave / 8 % 2, Hidden % 16]>()
                    .collect::<m![
                        Wave % 8,
                        Experts % SuperGroup,
                        Wave / 8 / 2,
                        Hidden % ({ Gk<Hidden, Intermediate> }) / 16
                    ], m![Wave / 8 % 2, Hidden % 16]>()
                    .to_trf();
                let s_grp = gu_scales_grp.view().tile::<m![Experts / PairGroup], 1, m![
                    Experts / PairGroup = 1 # (Experts / PairGroup),
                    Experts % SuperGroup,
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16
                ]>(grp);
                let act_vrf: VrfTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    GuKept<Hidden, Intermediate>,
                    m![Experts % SuperGroup, Wave / 8, Wave % 8],
                > = device
                    .sub
                    .begin(x_scales)
                    .fetch::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                    .collect::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                    .to_vrf();
                let mut out: MidGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                > = DmTensor::new();
                for sub in 0..(BlockedGuBlock::<Hidden, Intermediate>::SIZE / 16) {
                    let s_sub = s_grp
                        .clone()
                        .tile::<m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                            Term,
                            Intermediate % 16
                        ]>(sub);
                    let s_vrf: VrfTensor<
                        f32,
                        Chips,
                        ExpCluster<Experts>,
                        GuKept<Hidden, Intermediate>,
                        m![Experts % SuperGroup, Term, Intermediate % 16 / 8, Intermediate % 8],
                    > = device
                        .sub
                        .begin(s_sub)
                        .fetch::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![
                            Intermediate % 8
                        ]>()
                        .collect::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![
                            Intermediate % 8
                        ]>()
                        .to_vrf();
                    let scaled_sub: DmTensor<
                        f32,
                        Chips,
                        ExpCluster<Experts>,
                        GuKept<Hidden, Intermediate>,
                        m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8,
                            Wave % 8
                        ],
                    > = device
                        .main
                        .begin(gu_codes.view().tile::<
                            m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16],
                            1,
                            m![
                                Experts % SuperGroup,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                    1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ],
                        >(sub))
                        .fetch::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                            Intermediate % 8 / 4
                        ], m![Intermediate % 4, Hidden % 8]>()
                        .collect::<m![
                            (
                                Experts % SuperGroup,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % ({ Gk<Hidden, Intermediate> }) / 8
                            ),
                            Intermediate % 8 / 4
                        ], m![Intermediate % 4, Hidden % 8]>()
                        .contract_outer::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                            Wave / 8
                        ], m![Intermediate % 8, Hidden % 8], _, _, _>(&x_trf)
                        .contract_packet::<m![Intermediate % 8]>()
                        .contract_time::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8
                        ]>()
                        .contract_lane::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<GuKept<Hidden, Intermediate>, m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ]>(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8,
                            Wave % 8 / 4
                        ], m![Wave % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &s_vrf)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_vrf)
                        .vector_widen_concat::<m![
                            Experts % SuperGroup,
                            Term,
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>()
                        .vector_final()
                        .commit_trim::<m![Wave % 8]>()
                        .commit();
                    drop(s_vrf);
                    for hg in 0..(SuperGroup::SIZE / HgWidth::<Wave>::SIZE) {
                        let up_vrf: VrfTensor<
                            f32,
                            Chips,
                            ExpCluster<Experts>,
                            GuKept<Hidden, Intermediate>,
                            m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8,
                                Wave % 8
                            ],
                        > = device
                            .sub
                            .begin(
                                scaled_sub
                                    .view()
                                    .tile::<m![Experts % SuperGroup / ({ Hgw<Wave> })], 1, m![
                                        Experts % SuperGroup / ({ Hgw<Wave> }) =
                                            1 # (SuperGroup / ({ Hgw<Wave> })),
                                        Experts % ({ Hgw<Wave> }),
                                        Term,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(hg)
                                    .tile::<m![Term], 1, m![
                                        Experts % SuperGroup / ({ Hgw<Wave> }) =
                                            1 # (SuperGroup / ({ Hgw<Wave> })),
                                        Experts % ({ Hgw<Wave> }),
                                        Term = 1 # 2,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(1),
                            )
                            .fetch::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .collect::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .to_vrf();
                        let mid_sums = device
                            .main
                            .begin(
                                scaled_sub
                                    .view()
                                    .tile::<m![Experts % SuperGroup / ({ Hgw<Wave> })], 1, m![
                                        Experts % SuperGroup / ({ Hgw<Wave> }) =
                                            1 # (SuperGroup / ({ Hgw<Wave> })),
                                        Experts % ({ Hgw<Wave> }),
                                        Term,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(hg)
                                    .tile::<m![Term], 1, m![
                                        Experts % SuperGroup / ({ Hgw<Wave> }) =
                                            1 # (SuperGroup / ({ Hgw<Wave> })),
                                        Experts % ({ Hgw<Wave> }),
                                        Term = 1 # 2,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(0),
                            )
                            .fetch::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .collect::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8,
                                Wave % 8 / 4
                            ], m![Wave % 4]>()
                            .vector_silu()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                            .vector_widen_concat::<m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .vector_final();
                        let out_v = out
                            .view_mut()
                            .tile::<m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16], 1, m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                    1 #{!} (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                Experts % SuperGroup,
                                Wave,
                                Intermediate % 16
                            ]>(sub)
                            .tile::<m![Experts % SuperGroup / ({ Hgw<Wave> })], 1, m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                    1 #{!} (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                Experts % SuperGroup / ({ Hgw<Wave> }) =
                                    1 #{!} (SuperGroup / ({ Hgw<Wave> })),
                                Experts % ({ Hgw<Wave> }),
                                Wave,
                                Intermediate % 16
                            ]>(hg);
                        Rounded::tail::<
                            _,
                            _,
                            _,
                            _,
                            m![Wave % 8],
                            m![
                                Experts % ({ Hgw<Wave> }),
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8 / 4,
                                Wave % 8
                            ],
                            m![Intermediate % 4],
                            _,
                            _,
                        >(mid_sums, out_v);
                    }
                }
                out
            };

            let run_down_grp = |device: &mut Device,
                                down_codes: &DownCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >,
                                mid_local: &MidLocalGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            >,
                                grp: usize|
             -> DownOutPackedGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > {
                let down_scale_vrf: VrfTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    DownOutGrpSlices<Experts, Hidden, Intermediate>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(
                        down_scales_grp
                            .view()
                            .tile::<m![Experts / PairGroup], 1, m![
                                Experts / PairGroup = 1 # (Experts / PairGroup),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>(grp),
                    )
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let mut out_waves: DmTensor<
                    bf16,
                    Chips,
                    ExpCluster<Experts>,
                    DownOutGrpSlices<Experts, Hidden, Intermediate>,
                    m![Wave / 8, Wave % 8, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = DmTensor::new();
                // SAFETY: `Wave == (Wave / 8, Wave % 8)`.
                let mid_split: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    ExpCluster<Experts>,
                    DownSlices<Hidden, Intermediate>,
                    m![
                        Intermediate % ({ Dk<Intermediate> }) / 16,
                        Experts % SuperGroup,
                        Wave / 8,
                        Wave % 8,
                        Intermediate % 16
                    ],
                > = unsafe { mid_local.view().reshape() };
                if const {
                    SuperGroup::SIZE * Wave::SIZE * BlockedDownK::<Intermediate>::SIZE * 2
                        <= crate::specialize::TRF
                } {
                    let mid_trf: TrfTensor<
                        bf16,
                        Chips,
                        ExpCluster<Experts>,
                        DownSlices<Hidden, Intermediate>,
                        m![Wave % 8],
                        m![Experts % SuperGroup, Wave / 8, Intermediate % ({ Dk<Intermediate> })],
                    > = device
                        .sub
                        .begin(mid_split)
                        .fetch::<m![
                            Wave % 8,
                            Experts % SuperGroup,
                            Wave / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 16
                        ], m![Intermediate % 16]>()
                        .collect::<m![
                            Wave % 8,
                            Experts % SuperGroup,
                            Wave / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 16
                        ], m![Intermediate % 16]>()
                        .to_trf();
                    let down_sums = device
                        .main
                        .begin(down_codes.view())
                        .fetch::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 4,
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .fetch_table_lookup::<bf16>()
                        .collect::<m![
                            (
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % ({ Dk<Intermediate> }) / 4
                            ),
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .contract_outer::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 4,
                            Wave / 8
                        ], m![Hidden % 8, Intermediate % 4], _, _, _>(&mid_trf)
                        .contract_packet::<m![Hidden % 8]>()
                        .contract_time::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Wave / 8
                        ]>()
                        .contract_lane::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Wave / 8,
                            Hidden % 8
                        ], m![Wave % 8]>(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            DownOutGrpSlices<Experts, Hidden, Intermediate>,
                            m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Wave / 8, Hidden % 8],
                        >(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<
                            m![
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Wave / 8,
                                Hidden % 8,
                                Wave % 8 / 4
                            ],
                            m![Wave % 4],
                        >()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &down_scale_vrf)
                        .vector_widen_concat::<
                            m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Wave / 8, Hidden % 8],
                            m![Wave % 8],
                        >()
                        .vector_final();
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![Wave % 8],
                        m![
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Wave / 8,
                            Hidden % 8 / 4,
                            Wave % 8
                        ],
                        m![Hidden % 4],
                        _,
                        _,
                    >(down_sums, out_waves.view_mut());
                } else {
                    for w8 in 0..(Wave::SIZE / 8) {
                        let mid_w8 = mid_split.clone().tile::<m![Wave / 8], 1, m![
                            Intermediate % ({ Dk<Intermediate> }) / 16,
                            Experts % SuperGroup,
                            Wave / 8 = 1 # (Wave / 8),
                            Wave % 8,
                            Intermediate % 16
                        ]>(w8);
                        let mid_trf: TrfTensor<
                            bf16,
                            Chips,
                            ExpCluster<Experts>,
                            DownSlices<Hidden, Intermediate>,
                            m![Wave % 8],
                            m![Experts % SuperGroup, Intermediate % ({ Dk<Intermediate> })],
                        > = device
                            .sub
                            .begin(mid_w8)
                            .fetch::<m![
                                Wave % 8,
                                Experts % SuperGroup,
                                Intermediate % ({ Dk<Intermediate> }) / 16
                            ], m![Intermediate % 16]>()
                            .collect::<m![
                                Wave % 8,
                                Experts % SuperGroup,
                                Intermediate % ({ Dk<Intermediate> }) / 16
                            ], m![Intermediate % 16]>()
                            .to_trf();
                        let down_sums = device
                            .main
                            .begin(down_codes.view())
                            .fetch::<m![
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % ({ Dk<Intermediate> }) / 4,
                                Hidden % 8 / 4
                            ], m![Hidden % 4, Intermediate % 4]>()
                            .fetch_table_lookup::<bf16>()
                            .collect::<m![
                                (
                                    Experts % SuperGroup,
                                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                    Intermediate % ({ Dk<Intermediate> }) / 4
                                ),
                                Hidden % 8 / 4
                            ], m![Hidden % 4, Intermediate % 4]>()
                            .contract_outer::<m![
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % ({ Dk<Intermediate> }) / 4
                            ], m![Hidden % 8, Intermediate % 4], _, _, _>(&mid_trf)
                            .contract_packet::<m![Hidden % 8]>()
                            .contract_time::<m![
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                            ]>()
                            .contract_lane::<m![
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Hidden % 8
                            ], m![Wave % 8]>(LaneMode::Interleaved)
                            .vector_init()
                            .vector_inter_slice_reduce::<
                                DownOutGrpSlices<Experts, Hidden, Intermediate>,
                                m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                            >(InterSliceReduceOpF32::Add)
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<
                                m![
                                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                    Hidden % 8,
                                    Wave % 8 / 4
                                ],
                                m![Wave % 4],
                            >()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &down_scale_vrf)
                            .vector_widen_concat::<
                                m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                                m![Wave % 8],
                            >()
                            .vector_final();
                        let out_w8 = out_waves.view_mut().tile::<m![Wave / 8], 1, m![
                            Wave / 8 = 1 #{!} (Wave / 8),
                            Wave % 8,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(w8);
                        Rounded::tail::<
                            _,
                            _,
                            _,
                            _,
                            m![Wave % 8],
                            m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 4, Wave % 8],
                            m![Hidden % 4],
                            _,
                            _,
                        >(down_sums, out_w8);
                    }
                }
                // SAFETY: `(Wave / 8, Wave % 8) == Wave`.
                let down_dm: DownOutGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                > = unsafe { out_waves.reshape() };
                if const { ScatterPack::<Hidden, Intermediate>::SIZE > 1 } {
                    // SAFETY: `H / Dhb == (H / ScatterH, ScatterPack)` and `Dgi == 1`.
                    let dm_r: DmTensor<
                        bf16,
                        Chips,
                        ExpCluster<Experts>,
                        m![
                            Hidden / ({ Sh<Hidden, Intermediate> }),
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> }),
                            Experts % SuperGroup
                        ],
                        m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Wave % ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Hidden % 16
                        ],
                    > = unsafe { down_dm.reshape() };
                    let inter: DmTensor<
                        bf16,
                        Chips,
                        ExpCluster<Experts>,
                        m![
                            Hidden / ({ Sh<Hidden, Intermediate> }),
                            Wave % ({ Sp<Hidden, Intermediate> }),
                            Experts % SuperGroup
                        ],
                        m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % 16
                        ],
                    > = device
                        .sub
                        .begin(dm_r.view())
                        .fetch::<m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Wave % ({ Sp<Hidden, Intermediate> })
                        ], m![Hidden % 16]>()
                        .switch::<m![
                            Hidden / ({ Sh<Hidden, Intermediate> }),
                            Wave % ({ Sp<Hidden, Intermediate> }),
                            Experts % SuperGroup
                        ], m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> })
                        ]>(SwitchConfig::InterTranspose {
                            slice1: ScatterPack::<Hidden, Intermediate>::SIZE,
                            slice0: SuperGroup::SIZE,
                            time0: 1,
                        })
                        .collect::<m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> })
                        ], m![Hidden % 16]>()
                        .commit_trim::<m![Hidden % 16]>()
                        .commit();
                    drop(dm_r);
                    let packed_4d: DmTensor<
                        bf16,
                        Chips,
                        ExpCluster<Experts>,
                        m![
                            Hidden / ({ Sh<Hidden, Intermediate> }),
                            Wave % ({ Sp<Hidden, Intermediate> }),
                            Experts % SuperGroup
                        ],
                        m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16,
                            Hidden % 16
                        ],
                    > = device
                        .sub
                        .begin(inter.view())
                        .fetch::<m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16
                        ], m![Hidden % 16]>()
                        .collect::<m![
                            Wave / ({ Sp<Hidden, Intermediate> }),
                            Hidden % ({ Sh<Hidden, Intermediate> })
                                / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 16
                        ], m![Hidden % 16]>()
                        .commit_trim::<m![Hidden % 16]>()
                        .commit();
                    drop(inter);
                    // SAFETY: `Dgi == 1` and `(H % ScatterH / Dhb, Dhb / 16, 16) == H % ScatterH`.
                    unsafe { packed_4d.reshape() }
                } else {
                    // SAFETY: `ScatterPack == 1` preserves `DownOutGrpSlices` and `[Wave, H % Dhb]`.
                    unsafe { down_dm.reshape() }
                }
            };

            let mut g_a = HbmTensor::<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut g_b = HbmTensor::<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut s_a = HbmTensor::<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut s_b = HbmTensor::<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut mid_staged_a: MidStagedGrpHbm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > = HbmTensor::new();
            let mut mid_staged_b: MidStagedGrpHbm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > = HbmTensor::new();

            let mut xf8_a: BatchXF8GrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > = DmTensor::new();
            let mut gu_a: GuCodesGrpDm<Experts, Hidden, Intermediate, Chips, ExpCluster<Experts>> =
                DmTensor::new();
            let mut down_a: DownCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            > = DmTensor::new();

            let num_grps = Experts::SIZE / PairGroup::SIZE;
            if const {
                (Experts::SIZE / PairGroup::SIZE) >= 2
                    && (Experts::SIZE / PairGroup::SIZE).is_multiple_of(2)
            } {
                let mut gu_b: GuCodesGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Chips,
                    ExpCluster<Experts>,
                > = DmTensor::new();
                let mut down_b: DownCodesGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Chips,
                    ExpCluster<Experts>,
                > = DmTensor::new();

                stage_g_grp(device, 0, &mut g_a);
                let x0 = gather_grp(device, &g_a);
                stage_s_grp(device, 0, &mut s_a);
                load_gu_grp_into(device, 0, &mut gu_a);
                load_down_grp_into(device, 0, &mut down_a);
                load_gu_grp_into(device, 1, &mut gu_b);
                let xs0 = quantize_x_grp_into::<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                >(device, x0, &mut xf8_a);
                let mid0 = run_gu_and_swiglu_grp(device, &gu_a, &xf8_a, xs0.view(), 0);
                drop(xs0);
                stage_mid_to_hbm_into::<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                >(device, mid0, &mut mid_staged_a);

                for pair in 0..(num_grps / 2) {
                    let g0 = 2 * pair;
                    let g1 = g0 + 1;

                    let mid_r0 = load_mid_from_hbm::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &mid_staged_a);
                    stage_g_grp(device, g1, &mut g_b);
                    let x1 = gather_grp(device, &g_b);
                    stage_s_grp(device, g1, &mut s_b);
                    load_down_grp_into(device, g1, &mut down_b);
                    if g1 + 1 < num_grps {
                        load_gu_grp_into(device, g1 + 1, &mut gu_a);
                    }
                    let dm0 = run_down_grp(device, &down_a, &mid_r0, g0);
                    drop(mid_r0);
                    let xs1 = quantize_x_grp_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, x1, &mut xf8_a);
                    let mid1 = run_gu_and_swiglu_grp(device, &gu_b, &xf8_a, xs1.view(), g1);
                    drop(xs1);
                    scatter_grp(device, &mut slot_out, &s_a, dm0);
                    stage_mid_to_hbm_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, mid1, &mut mid_staged_b);

                    let mid_r1 = load_mid_from_hbm::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &mid_staged_b);
                    if g1 + 1 < num_grps {
                        let g2 = g1 + 1;
                        stage_g_grp(device, g2, &mut g_a);
                        let x2 = gather_grp(device, &g_a);
                        stage_s_grp(device, g2, &mut s_a);
                        load_down_grp_into(device, g2, &mut down_a);
                        if g2 + 1 < num_grps {
                            load_gu_grp_into(device, g2 + 1, &mut gu_b);
                        }
                        let dm1 = run_down_grp(device, &down_b, &mid_r1, g1);
                        drop(mid_r1);
                        let xs2 = quantize_x_grp_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, x2, &mut xf8_a);
                        let mid2 = run_gu_and_swiglu_grp(device, &gu_a, &xf8_a, xs2.view(), g2);
                        drop(xs2);
                        scatter_grp(device, &mut slot_out, &s_b, dm1);
                        stage_mid_to_hbm_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, mid2, &mut mid_staged_a);
                    } else {
                        let dm1 = run_down_grp(device, &down_b, &mid_r1, g1);
                        drop(mid_r1);
                        scatter_grp(device, &mut slot_out, &s_b, dm1);
                    }
                }
            } else {
                for grp in 0..num_grps {
                    stage_g_grp(device, grp, &mut g_a);
                    let x_a = gather_grp(device, &g_a);
                    stage_s_grp(device, grp, &mut s_a);
                    load_gu_grp_into(device, grp, &mut gu_a);
                    let xs_cur = quantize_x_grp_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, x_a, &mut xf8_a);
                    load_down_grp_into(device, grp, &mut down_a);
                    let mid = run_gu_and_swiglu_grp(device, &gu_a, &xf8_a, xs_cur.view(), grp);
                    drop(xs_cur);
                    stage_mid_to_hbm_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, mid, &mut mid_staged_a);
                    let mid_r = load_mid_from_hbm::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &mid_staged_a);
                    let dm = run_down_grp(device, &down_a, &mid_r, grp);
                    drop(mid_r);
                    scatter_grp(device, &mut slot_out, &s_a, dm);
                }
            }
        } else {
            let gather_dm: ExpertPacked<i32, Experts, Rows, Chips> = device
                .main
                .begin(src_row_dm.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(
                    FxpBinaryOp::MulInt,
                    const { (Hidden::SIZE * size_of::<bf16>()) as i32 },
                )
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
            let waves_hbm = waves_pair.to_hbm(&mut device.tdma);
            let mut gather_all =
                HbmTensor::<i32, Chips, m![Experts, { Mw<Rows, Wave> }, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                gather_dm
                    .view()
                    .reshape::<Chips, Cluster, m![Experts # 256], m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .to_hbm_view(&mut device.tdma, gather_all.view_mut());
            let mut scatter_all =
                HbmTensor::<i32, Chips, m![Experts, { Mw<Rows, Wave> }, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                scatter_dm
                    .view()
                    .reshape::<Chips, Cluster, m![Experts # 256], m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .to_hbm_view(&mut device.tdma, scatter_all.view_mut());
            let num_active = num_active_hbm.extent::<m![Experts]>();
            let active_experts = compact_active_experts::<Experts, Chips>(
                device,
                &waves_hbm,
                self.local_ids.borrow(),
                &num_active_hbm,
            );
            let mut x_buf: BatchXDm<Hidden, Intermediate, Wave, Chips, Cluster> = DmTensor::new();
            let mut gu_out_buf: GuOutDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                DmTensor::new();
            let mut down_out_buf: DownOutDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                DmTensor::new();
            let mut g_buf = HbmTensor::<i32, Chips, m![Wave]>::new();
            let mut s_buf = HbmTensor::<i32, Chips, m![Wave]>::new();

            for idx in 0..num_active {
                let e = (active_experts
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(idx)
                    .to_spm(&mut device.tdma) as usize)
                    % Experts::SIZE;
                let mut waves_e_hbm = HbmTensor::<i32, Chips, m![1]>::new();
                waves_hbm
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(e)
                    .to_hbm_view(&mut device.tdma, waves_e_hbm.view_mut());
                let waves_e_val = waves_e_hbm.view().to_spm(&mut device.tdma) as usize;
                let e_pair = e / PairGroup::SIZE;
                let e_cl = (e % PairGroup::SIZE) / SuperGroup::SIZE;
                let e_sub = e % SuperGroup::SIZE;

                let tail_start = 0usize;
                let tail_waves = waves_e_val - tail_start;
                if tail_waves > 0 {
                    let mut gu_tail: GuCodesDm<Hidden, Intermediate, Chips, Cluster> =
                        DmTensor::new();
                    let mut down_tail: DownCodesDm<Hidden, Intermediate, Chips, Cluster> =
                        DmTensor::new();
                    gu_codes_all
                        .view()
                        .tile::<m![Experts / PairGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Hidden / ({ Gk<Hidden, Intermediate> }),
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>(e_pair)
                        .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Hidden / ({ Gk<Hidden, Intermediate> }),
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>(e_cl)
                        .tile::<m![Experts % SuperGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Hidden / ({ Gk<Hidden, Intermediate> }),
                            Experts % SuperGroup = 1 # SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % ({ Gk<Hidden, Intermediate> }) / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>(e_sub)
                        .to_dm_view(&mut device.tdma, gu_tail.view_mut());
                    down_codes_all
                        .view()
                        .tile::<m![Experts / PairGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate / ({ Dk<Intermediate> }),
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>(e_pair)
                        .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate / ({ Dk<Intermediate> }),
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>(e_cl)
                        .tile::<m![Experts % SuperGroup], 1, m![
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate / ({ Dk<Intermediate> }),
                            Experts % SuperGroup = 1 # SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % ({ Dk<Intermediate> }) / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>(e_sub)
                        .to_dm_view(&mut device.tdma, down_tail.view_mut());
                    let gu_scale_tail_dm: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        GuKept<Hidden, Intermediate>,
                        m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16
                        ],
                    > = gu_scales_all
                        .view()
                        .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Experts / PairGroup,
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16
                        ]>(e_cl)
                        .tile::<m![Experts / PairGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16
                        ]>(e_pair)
                        .tile::<m![Experts % SuperGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Experts % SuperGroup = 1 # SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16
                        ]>(e_sub)
                        .to_dm(&mut device.tdma);
                    let s_vrf: GuScaleVrf<Hidden, Intermediate, Chips, Cluster> = device
                        .sub
                        .begin(gu_scale_tail_dm.view())
                        .fetch::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8
                        ], m![Intermediate % 8]>()
                        .collect::<m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8
                        ], m![Intermediate % 8]>()
                        .to_vrf();
                    let down_scale_tail_dm: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = down_scales_all
                        .view()
                        .tile::<m![Experts % PairGroup / SuperGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Experts % SuperGroup,
                            Experts / PairGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(e_cl)
                        .tile::<m![Experts % SuperGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Experts % SuperGroup = 1 # SuperGroup,
                            Experts / PairGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(e_sub)
                        .tile::<m![Experts / PairGroup], 1, m![
                            Experts % PairGroup / SuperGroup = 1 # 2,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Experts % SuperGroup = 1 # SuperGroup,
                            Experts / PairGroup = 1 # (Experts / PairGroup),
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(e_pair)
                        .to_dm(&mut device.tdma);
                    let down_scale_tail_vrf: DownScaleVrf<
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        Cluster,
                    > = device
                        .sub
                        .begin(down_scale_tail_dm.view())
                        .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .to_vrf();

                    for tw in 0..PairGroup::SIZE {
                        if tw < tail_waves {
                            let w = tail_start + tw;
                            gather_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> },
                                    Wave
                                ]>(e)
                                .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                    Wave
                                ]>(w)
                                .to_hbm_view(&mut device.tdma, g_buf.view_mut());
                            scatter_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> },
                                    Wave
                                ]>(e)
                                .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                                    Wave
                                ]>(w)
                                .to_hbm_view(&mut device.tdma, s_buf.view_mut());
                            x.view()
                                .gather::<m![Rows], m![Hidden]>()
                                .by_byte_offsets::<m![Wave]>(&g_buf)
                                .to_dm_view(&mut device.tdma, x_buf.view_mut());

                            type GuQuantOne<H, I, W> = Quantization<
                                m![W, H % ({ Gk<H, I> }) / 8],
                                m![W, H % ({ Gk<H, I> }) / 4],
                                H,
                                m![W],
                                GuScaleCopySlices<H, I>,
                                m![1],
                                m![W],
                            >;
                            // SAFETY: Each `I / Gb` block replica holds identical gathered rows.
                            let bx_one: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                Cluster,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave, Hidden % ({ Gk<Hidden, Intermediate> })],
                            > = unsafe { x_buf.view().reshape() };
                            let mut xs_rep: DmTensor<
                                f32,
                                Chips,
                                Cluster,
                                GuScaleCopySlices<Hidden, Intermediate>,
                                m![1, Wave / 2, Wave % 2],
                            > = DmTensor::new();
                            GuQuantOne::<Hidden, Intermediate, Wave>::scales_f32(
                                &mut device.main,
                                bx_one.clone(),
                            )
                            .commit_view(xs_rep.view_mut());
                            // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
                            let xs_s: DmTensorView<
                                '_,
                                f32,
                                Chips,
                                Cluster,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave],
                            > = unsafe { xs_rep.view().reshape() };
                            let x_fac: VrfTensor<
                                f32,
                                Chips,
                                Cluster,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave / 8, Wave % 8],
                            > = device
                                .sub
                                .begin(xs_s)
                                .fetch::<m![Wave / 8], m![Wave % 8]>()
                                .collect::<m![Wave / 8], m![Wave % 8]>()
                                .to_vrf();
                            let mut x_f8: BatchXF8Dm<Hidden, Intermediate, Wave, Chips, Cluster> =
                                DmTensor::new();
                            GuQuantOne::<Hidden, Intermediate, Wave>::rows(
                                &mut device.main,
                                bx_one,
                                &x_fac,
                            )
                            .commit_view(x_f8.view_mut());
                            // SAFETY: `(1, Wave / 2, Wave % 2) == Wave`.
                            let xs_flat: DmTensorView<
                                '_,
                                f32,
                                Chips,
                                Cluster,
                                GuScaleCopySlices<Hidden, Intermediate>,
                                m![Wave],
                            > = unsafe { xs_rep.view().reshape() };
                            let mut xs_kept: XScaleKeptDm<
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                Cluster,
                            > = DmTensor::new();
                            xs_flat
                                .slice_tile::<m![{ Gcp<Hidden, Intermediate> }], 1, m![
                                    Intermediate / ({ Gb<Hidden, Intermediate> }),
                                    { Gcp<Hidden, Intermediate> } = 1 # ({ Gcp<Hidden, Intermediate> })
                                ]>(0)
                                .to_dm_view(&mut device.tdma, xs_kept.view_mut());
                            let x_trf = load_x_f8_trf::<Hidden, Intermediate, Wave, Chips, Cluster>(
                                device,
                                x_f8.view(),
                            );
                            let a_vrf = load_gu_act_scale_vrf::<
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                Cluster,
                            >(device, xs_kept.view());
                            contract_gu_main::<Hidden, Intermediate, Wave, Chips, Cluster, _>(
                                device,
                                gu_tail.view(),
                                &x_trf,
                                &s_vrf,
                                &a_vrf,
                                gu_out_buf.view_mut(),
                            );

                            let mut mid_kept: MidDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                                DmTensor::new();
                            for sub in 0..(BlockedGuBlock::<Hidden, Intermediate>::SIZE / 16) {
                                let up_vrf: VrfTensor<
                                    f32,
                                    Chips,
                                    Cluster,
                                    GuKept<Hidden, Intermediate>,
                                    m![Wave, Intermediate % 16 / 8, Intermediate % 8],
                                > = device
                                    .sub
                                    .begin(
                                        gu_out_buf
                                            .view()
                                            .tile::<m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16], 1, m![
                                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                                    1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                                Term,
                                                Wave,
                                                Intermediate % 16
                                            ]>(sub)
                                            .tile::<m![Term], 1, m![
                                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                                    1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                                Term = 1 # 2,
                                                Wave,
                                                Intermediate % 16
                                            ]>(1),
                                    )
                                    .fetch::<m![Wave], m![Intermediate % 16]>()
                                    .fetch_cast::<f32>()
                                    .collect::<m![Wave, Intermediate % 16 / 8], m![
                                        Intermediate % 8
                                    ]>()
                                    .to_vrf();
                                device
                                    .main
                                    .begin(
                                        gu_out_buf
                                            .view()
                                            .tile::<m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16], 1, m![
                                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                                    1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                                Term,
                                                Wave,
                                                Intermediate % 16
                                            ]>(sub)
                                            .tile::<m![Term], 1, m![
                                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                                    1 # (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                                Term = 1 # 2,
                                                Wave,
                                                Intermediate % 16
                                            ]>(0),
                                    )
                                    .fetch::<m![Wave], m![Intermediate % 16]>()
                                    .fetch_cast::<f32>()
                                    .collect::<m![Wave, Intermediate % 16 / 8], m![
                                        Intermediate % 8
                                    ]>()
                                    .vector_init()
                                    .vector_intra_slice_tag(TagMode::Zero)
                                    .vector_narrow_split::<m![Wave, Intermediate % 16 / 4], m![
                                        Intermediate % 4
                                    ]>()
                                    .vector_silu()
                                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                                    .vector_widen_concat::<m![Wave, Intermediate % 16 / 8], m![
                                        Intermediate % 8
                                    ]>()
                                    .vector_final()
                                    .cast::<bf16, m![Intermediate % 8 # 16]>()
                                    .commit_trim::<m![Intermediate % 8]>()
                                    .commit_view(mid_kept.view_mut().tile::<
                                        m![Intermediate % ({ Gb<Hidden, Intermediate> }) / 16],
                                        1,
                                        m![
                                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16 =
                                                1 #{!} (Intermediate % ({ Gb<Hidden, Intermediate> }) / 16),
                                            Wave,
                                            Intermediate % 16
                                        ],
                                    >(sub));
                            }
                            let mid_local =
                                mid_dm_local::<Hidden, Intermediate, Wave, Chips, Cluster, m![1]>(
                                    device, mid_kept,
                                );

                            let mid_trf = load_mid_trf::<Hidden, Intermediate, Wave, Chips, Cluster>(
                                device,
                                mid_local.view(),
                            );
                            contract_down_scaled_main::<
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                Cluster,
                                _,
                            >(
                                device,
                                down_tail.view(),
                                &mid_trf,
                                &down_scale_tail_vrf,
                                down_out_buf.view_mut(),
                            );

                            slot_out
                                .view_mut()
                                .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                                .by_byte_offsets::<m![Wave]>(s_buf.view())
                                .from_dm_view(&mut device.tdma, down_out_buf.view());
                        }
                    }
                }
            }
        }

        combine_topk::<Rows, Hidden, TopK, Chips>(device, &slot_out, &routes.weights, live_rows)
    }
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<
            Experts,
            Hidden,
            Intermediate,
            Chips,
            GuCodes,
            GuScales,
            DownCodes,
            DownScales,
            true,
        >,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuBlockedPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownBlockedPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, routes): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        self.run_live(device, x, routes, None)
    }
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, &Value<Chips>),
        &Routes<Rows, TopK, Chips>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<
            Experts,
            Hidden,
            Intermediate,
            Chips,
            GuCodes,
            GuScales,
            DownCodes,
            DownScales,
            true,
        >,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuBlockedPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownBlockedPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, live), routes): (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, &Value<Chips>),
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        self.run_live(device, x, routes, Some(*live))
    }
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    LocalIds,
    RowRanks,
>
    Op<(
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
        &Value<Chips>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<
            Experts,
            Hidden,
            Intermediate,
            Chips,
            GuCodes,
            GuScales,
            DownCodes,
            DownScales,
            true,
        >,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuBlockedPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownBlockedPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleBlockLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, routes, live): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        self.run_live(device, x, routes, Some(live))
    }
}

fn build_keys_packed<Rows: AxisName, Experts: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    indices: &HbmTensor<i32, Chips, m![Rows, TopK, 1 # 2]>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
) -> (
    ExpertPacked<i32, Experts, Rows, Chips>,
    ExpertPacked<i32, Experts, Rows, Chips>,
) {
    let local_dm: ExpertPair<i32, Experts, Chips> = local_ids.to_dm(&mut device.tdma);
    let target_dm: ExpertRow<i32, Experts, Chips> = device
        .main
        .begin(local_dm.view())
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let target_vrf: ExpertRowOp<i32, Experts, Chips> = device
        .sub
        .begin(target_dm.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();

    // SAFETY: Dense `2` preserves identical element layout for contiguous HBM reads.
    let ranks_1_dense: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, 2]> =
        unsafe { row_ranks.view().reshape::<Chips, m![Rows, 2]>() }.to_dm(&mut device.tdma);
    // SAFETY: Odd lanes are unused padding (`1 # 2`).
    let ranks_1: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, 1 # 2]> =
        unsafe { ranks_1_dense.reshape() };
    let ranks_1_packed: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows / 2, Rows % 2]> = device
        .main
        .begin(ranks_1.view())
        .fetch::<m![Rows], m![1 # 2]>()
        .collect::<m![Rows], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
        .commit_trim::<m![Rows % 2]>()
        .commit();
    let ranks_hbm: HbmTensor<i32, Chips, m![Rows / 2, Rows % 2]> =
        ranks_1_packed.to_hbm(&mut device.tdma);
    let ranks_bcast: DmTensor<i32, Chips, Cluster, m![256], m![Rows / 2, Rows % 2]> =
        ranks_hbm.to_dm(&mut device.tdma);
    // SAFETY: Every slice holds the same packed shifted row ranks; `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
    let ranks_dm: ExpertPacked<i32, Experts, Rows, Chips> = unsafe { ranks_bcast.reshape() };

    // SAFETY: Dense `2` avoids 4-B strided HBM reads while preserving exact memory layout.
    let idx_1_dense: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, TopK, 2]> =
        unsafe { indices.view().reshape::<Chips, m![Rows, TopK, 2]>() }.to_dm(&mut device.tdma);
    // SAFETY: Odd lanes are unused padding (`1 # 2`).
    let idx_1: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, TopK, 1 # 2]> =
        unsafe { idx_1_dense.reshape() };
    let mut idx_packed_1: DmTensor<i32, Chips, Cluster, m![1 # 256], m![TopK, Rows / 2, Rows % 2]> =
        DmTensor::new();
    #[unroll]
    for k in 0..TopK::SIZE {
        let col_k = idx_1
            .view()
            .tile::<m![TopK], 1, m![Rows, TopK = 1 # TopK, 1 # 2]>(k);
        device
            .main
            .begin(col_k)
            .fetch::<m![Rows], m![1 # 2]>()
            .collect::<m![Rows], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
            .commit_trim::<m![Rows % 2]>()
            .commit_view(idx_packed_1.view_mut().tile::<m![TopK], 1, m![
                TopK = 1 #{!} TopK,
                Rows / 2,
                Rows % 2
            ]>(k));
    }
    // SAFETY: `(Rows / 2, Rows % 2) == (RowHalves, HalfRowsVecs, 8)`.
    let idx_packed_hbm: HbmTensor<i32, Chips, m![TopK, RowHalves, { Hrv<Rows> }, 8]> = unsafe {
        idx_packed_1.reshape::<Chips, Cluster, m![1 # 256], m![TopK, RowHalves, { Hrv<Rows> }, 8]>()
    }
    .to_hbm(&mut device.tdma);

    // SAFETY: `(Rows / 8, Rows % 8) == (RowHalves, HalfRowsVecs, 8)`.
    let ranks_halves: DmTensorView<
        '_,
        i32,
        Chips,
        Cluster,
        m![Experts # 256],
        m![RowHalves, { Hrv<Rows> }, 8],
    > = unsafe { ranks_dm.view().reshape() };

    let mut ids_0: DmTensor<i32, Chips, Cluster, m![256], m![TopK, { Hrv<Rows> }, 8]> =
        DmTensor::new();
    let mut ids_1: DmTensor<i32, Chips, Cluster, m![256], m![TopK, { Hrv<Rows> }, 8]> =
        DmTensor::new();
    idx_packed_hbm
        .view()
        .tile::<m![RowHalves], 1, m![TopK, RowHalves = 1 # RowHalves, { Hrv<Rows> }, 8]>(0)
        .to_dm_view(&mut device.tdma, ids_0.view_mut());
    idx_packed_hbm
        .view()
        .tile::<m![RowHalves], 1, m![TopK, RowHalves = 1 # RowHalves, { Hrv<Rows> }, 8]>(1)
        .to_dm_view(&mut device.tdma, ids_1.view_mut());

    let run_half = |device: &mut Device,
                    ids_raw: &DmTensor<
        i32,
        Chips,
        Cluster,
        m![256],
        m![TopK, { Hrv<Rows> }, 8],
    >,
                    h: usize|
     -> ExpertHalfVec<i32, Experts, Rows, Chips> {
        // SAFETY: Every slice holds the same packed routing indices for this half.
        let ids_h: DmTensorView<
            '_,
            i32,
            Chips,
            Cluster,
            m![Experts # 256],
            m![TopK, { Hrv<Rows> }, 8],
        > = unsafe { ids_raw.view().reshape() };
        let ranks_h_vrf: ExpertHalfVecOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(ranks_halves.tile::<m![RowHalves], 1, m![
                RowHalves = 1 # RowHalves,
                { Hrv<Rows> },
                8
            ]>(h))
            .fetch::<m![{ Hrv<Rows> }], m![8]>()
            .collect::<m![{ Hrv<Rows> }], m![8]>()
            .to_vrf();

        let col_0 = ids_h.tile::<m![TopK], 1, m![TopK = 1 # TopK, { Hrv<Rows> }, 8]>(0);
        let diff_0: ExpertHalfVec<i32, Experts, Rows, Chips> = device
            .main
            .begin(col_0)
            .fetch::<m![{ Hrv<Rows> }], m![8]>()
            .collect::<m![{ Hrv<Rows> }], m![8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
            .vector_final()
            .commit_trim::<m![8]>()
            .commit();
        let mut keys_h: ExpertHalfVec<i32, Experts, Rows, Chips> = device
            .main
            .begin(diff_0.view())
            .fetch::<m![{ Hrv<Rows> }], m![8]>()
            .collect::<m![{ Hrv<Rows> }], m![8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &ranks_h_vrf),
            )
            .vector_final()
            .commit_trim::<m![8]>()
            .commit();

        fn merge_k<Rows: AxisName, Experts: AxisName, TopK: AxisName, Chips: M, const K: usize>(
            device: &mut Device,
            ids_h: &DmTensorView<
                '_,
                i32,
                Chips,
                Cluster,
                m![Experts # 256],
                m![TopK, { Hrv<Rows> }, 8],
            >,
            target_vrf: &ExpertRowOp<i32, Experts, Chips>,
            ranks_h_vrf: &ExpertHalfVecOp<i32, Experts, Rows, Chips>,
            keys_h: ExpertHalfVec<i32, Experts, Rows, Chips>,
        ) -> ExpertHalfVec<i32, Experts, Rows, Chips> {
            if const { K >= TopK::SIZE } {
                return keys_h;
            }
            let col_k = ids_h.tile::<m![TopK], 1, m![TopK = 1 # TopK, { Hrv<Rows> }, 8]>(K);
            let diff: ExpertHalfVec<i32, Experts, Rows, Chips> = device
                .main
                .begin(col_k)
                .fetch::<m![{ Hrv<Rows> }], m![8]>()
                .collect::<m![{ Hrv<Rows> }], m![8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, target_vrf)
                .vector_final()
                .commit_trim::<m![8]>()
                .commit();
            let keys_vrf: ExpertHalfVecOp<i32, Experts, Rows, Chips> = device
                .sub
                .begin(keys_h.view())
                .fetch::<m![{ Hrv<Rows> }], m![8]>()
                .collect::<m![{ Hrv<Rows> }], m![8]>()
                .to_vrf();
            device
                .main
                .begin(diff.view())
                .fetch::<m![{ Hrv<Rows> }], m![8]>()
                .collect::<m![{ Hrv<Rows> }], m![8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(NOT_MATCHED, -1).rf(MATCHED, ranks_h_vrf),
                )
                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(MATCHED, K as i32))
                .vector_clip(ClipBinaryOpI32::Max, &keys_vrf)
                .vector_final()
                .commit_trim::<m![8]>()
                .commit()
        }

        const {
            assert!(TopK::SIZE <= 16, "const-unrolled TopK supports up to 16");
        }
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 1>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 2>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 3>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 4>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 5>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 6>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 7>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 8>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 9>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 10>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 11>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 12>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 13>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 14>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h = merge_k::<Rows, Experts, TopK, Chips, 15>(
            device,
            &ids_h,
            &target_vrf,
            &ranks_h_vrf,
            keys_h,
        );
        keys_h
    };

    let keys_0 = run_half(device, &ids_0, 0);
    let keys_1 = run_half(device, &ids_1, 1);
    let mut keys_halves: DmTensor<
        i32,
        Chips,
        Cluster,
        m![Experts # 256],
        m![RowHalves, { Hrv<Rows> }, 8],
    > = DmTensor::new();
    keys_0.view().to_dm_view(
        &mut device.tdma,
        keys_halves.view_mut().tile::<m![RowHalves], 1, m![
            RowHalves = 1 #{!} RowHalves,
            { Hrv<Rows> },
            8
        ]>(0),
    );
    keys_1.view().to_dm_view(
        &mut device.tdma,
        keys_halves.view_mut().tile::<m![RowHalves], 1, m![
            RowHalves = 1 #{!} RowHalves,
            { Hrv<Rows> },
            8
        ]>(1),
    );
    // SAFETY: `(RowHalves, HalfRowsVecs, 8) == (Rows / 8, Rows % 8)`.
    let keys: ExpertPacked<i32, Experts, Rows, Chips> = unsafe { keys_halves.reshape() };
    (keys, ranks_dm)
}

fn wave_stats<Experts: AxisName, Chips: M>(
    device: &mut Device,
    waves_pair: &ExpertPair<i32, Experts, Chips>,
) -> (
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![1]>,
) {
    let mut all: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = DmTensor::new();
    waves_pair
        .view()
        .to_dm_view(&mut device.tdma, all.view_mut());
    let reduce = |device: &mut Device, op: IntraSliceReduceOpI32| -> HbmTensor<i32, Chips, m![1]> {
        let reduced: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
            .main
            .begin(all.view())
            .fetch::<m![Experts], m![1 # 2]>()
            .collect::<m![Experts], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(op)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let mut out = HbmTensor::<i32, Chips, m![1]>::new();
        reduced.view().to_hbm_view(&mut device.tdma, out.view_mut());
        out
    };
    let max_hbm = reduce(device, IntraSliceReduceOpI32::Max);
    let min_hbm = reduce(device, IntraSliceReduceOpI32::Min);
    let active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
        .main
        .begin(all.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut active_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    active_dm
        .view()
        .to_hbm_view(&mut device.tdma, active_hbm.view_mut());
    (max_hbm, min_hbm, active_hbm)
}

fn compact_active_experts<Experts: AxisName, Chips: M>(
    device: &mut Device,
    waves: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    num_active_hbm: &HbmTensor<i32, Chips, m![1]>,
) -> HbmTensor<i32, Chips, m![Experts, 1 # 2]> {
    let num_active = num_active_hbm.extent::<m![Experts]>();
    let waves_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> =
        waves.to_dm(&mut device.tdma);
    let ids_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> =
        local_ids.to_dm(&mut device.tdma);
    let base_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = local_ids
        .view()
        .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(0)
        .to_dm(&mut device.tdma);
    let base_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
        .sub
        .begin(base_dm.view())
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    // Normalize shard-global expert IDs to local `0..Experts` so the `Experts` sentinel holds on every chip.
    let local_iota: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = device
        .main
        .begin(ids_vec.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &base_vrf)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let ids_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 8]> = device
        .sub
        .begin(local_iota.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .to_vrf();
    let mut eligible: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = device
        .main
        .begin(waves_vec.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NOT_MATCHED, Experts::SIZE as i32),
        )
        .vector_fxp(FxpBinaryOp::AddFxp, &ids_vrf)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();

    // Zero-init inactive tail slots so odd-count pair gathers read valid local expert 0.
    let mut active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = device
        .main
        .begin(local_iota.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    for slot in 0..num_active {
        let best: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(eligible.view())
            .fetch::<m![Experts], m![1 # 2]>()
            .collect::<m![Experts], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Min)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        device
            .main
            .begin(best.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                active_dm
                    .view_mut()
                    .tile::<m![Experts], 1, m![Experts = 1 #{!} Experts, 1 # 2]>(slot),
            );
        let best_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(best.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let diff: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = device
            .main
            .begin(eligible.view())
            .fetch::<m![Experts], m![1 # 2]>()
            .collect::<m![Experts], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let prev_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 8]> = device
            .sub
            .begin(eligible.view())
            .fetch::<m![Experts], m![1 # 2]>()
            .collect::<m![Experts], m![1 # 8]>()
            .to_vrf();
        eligible = device
            .main
            .begin(diff.view())
            .fetch::<m![Experts], m![1 # 2]>()
            .collect::<m![Experts], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, Experts::SIZE as i32).rf(NOT_MATCHED, &prev_vrf),
            )
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
    }
    // SAFETY: dense `2` keeps the `1 # 2` padding slot so TDMA writes one contiguous 2 KiB burst.
    let active_dense: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 2]> =
        unsafe { active_dm.reshape() };
    let active_hbm: HbmTensor<i32, Chips, m![Experts, 2]> = active_dense.to_hbm(&mut device.tdma);
    // SAFETY: odd lanes of `2` are `1 # 2` padding.
    unsafe { active_hbm.reshape() }
}

fn fill_packed<Rows: AxisName, Experts: AxisName, Chips: M>(
    device: &mut Device,
    template: &ExpertPacked<i32, Experts, Rows, Chips>,
    val: i32,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    if val == 0 {
        device
            .main
            .begin(template.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit()
    } else {
        device
            .main
            .begin(template.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, val)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit()
    }
}

fn copy_dm_pow2<
    D: MaterializableScalar,
    Chips: M,
    Experts: AxisName,
    Axis: M + Count,
    Inner: M,
    const K: usize,
>(
    device: &mut Device,
    src: &DmTensorView<'_, D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    src_off: usize,
    dst_off: usize,
) {
    src.tile::<Axis, K, m![{ Axis } = ({ Cl<K> }) # ({ Axis }), { Inner }]>(src_off)
        .to_dm_view(
            &mut device.tdma,
            dst.view_mut()
                .tile::<Axis, K, m![{ Axis } = ({ Cl<K> }) #{!} ({ Axis }), { Inner }]>(dst_off),
        );
}

fn try_copy_dm_exact<
    D: MaterializableScalar,
    Chips: M,
    Experts: AxisName,
    Axis: M + Count,
    Inner: M,
    const AXIS: usize,
    const K: usize,
>(
    device: &mut Device,
    (src, dst): (
        &DmTensorView<'_, D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    ),
    (src_off, dst_off, rem): (usize, usize, usize),
) -> bool {
    if const { Axis::SIZE == AXIS } && rem == K {
        copy_dm_pow2::<D, Chips, Experts, Axis, Inner, K>(device, src, dst, src_off, dst_off);
        true
    } else {
        false
    }
}

fn step_copy_dm<
    D: MaterializableScalar,
    Chips: M,
    Experts: AxisName,
    Axis: M + Count,
    Inner: M,
    const K: usize,
>(
    device: &mut Device,
    (src, dst): (
        &DmTensorView<'_, D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    ),
    (src_off, dst_off, rem): (&mut usize, &mut usize, &mut usize),
) {
    if const { Axis::SIZE >= K } && *rem >= K {
        copy_dm_pow2::<D, Chips, Experts, Axis, Inner, K>(device, src, dst, *src_off, *dst_off);
        *src_off += K;
        *dst_off += K;
        *rem -= K;
    }
}

fn copy_dm_span<D: MaterializableScalar, Chips: M, Experts: AxisName, Axis: M + Count, Inner: M>(
    device: &mut Device,
    src: &DmTensorView<'_, D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    mut src_off: usize,
    mut dst_off: usize,
    mut rem: usize,
) {
    let exact = try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 512, 511>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 256, 255>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 256, 254>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 128, 127>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 128, 126>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 64, 63>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 64, 62>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 64, 60>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 64, 56>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 64, 48>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 32, 31>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 32, 30>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 32, 28>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    ) || try_copy_dm_exact::<D, Chips, Experts, Axis, Inner, 32, 24>(
        device,
        (src, dst),
        (src_off, dst_off, rem),
    );
    if exact {
        return;
    }
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 256>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 128>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 64>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 32>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 16>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 8>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 4>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    step_copy_dm::<D, Chips, Experts, Axis, Inner, 2>(
        device,
        (src, dst),
        (&mut src_off, &mut dst_off, &mut rem),
    );
    if rem == 1 {
        copy_dm_pow2::<D, Chips, Experts, Axis, Inner, 1>(device, src, dst, src_off, dst_off);
        rem = 0;
    }
    debug_assert_eq!(rem, 0);
}

fn shift_packed<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    src: &ExpertPacked<i32, Experts, Rows, Chips>,
    fill: i32,
    left: bool,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    if const { STEP >= Rows::SIZE } {
        return fill_packed(device, src, fill);
    }
    if const { STEP == 1 } {
        // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
        let pairs_in: DmTensorView<
            '_,
            i32,
            Chips,
            Cluster,
            m![Experts # 256],
            m![Rows / 2, Rows % 2],
        > = unsafe { src.view().reshape() };
        let unpacked: DmTensor<
            i32,
            Chips,
            Cluster,
            m![Experts # 256],
            m![Rows / 2, Rows % 2, 1 # 2],
        > = device
            .main
            .begin(pairs_in)
            .fetch::<m![Rows / 2], m![Rows % 2]>()
            .collect::<m![Rows / 2], m![Rows % 2 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![Rows / 2, Rows % 2], m![1 # 8]>()
            .commit_trim::<m![1 # 2]>()
            .commit();
        // SAFETY: `(Rows / 2, Rows % 2) == Rows`.
        let flat_in: DmTensorView<'_, i32, Chips, Cluster, m![Experts # 256], m![Rows, 1 # 2]> =
            unsafe { unpacked.view().reshape() };
        let mut flat_out: DmTensor<i32, Chips, Cluster, m![Experts # 256], m![Rows, 1 # 2]> =
            if fill == 0 {
                device
                    .main
                    .begin(flat_in.clone())
                    .fetch::<m![Rows], m![1 # 2]>()
                    .collect::<m![Rows], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            } else {
                device
                    .main
                    .begin(flat_in.clone())
                    .fetch::<m![Rows], m![1 # 2]>()
                    .collect::<m![Rows], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                    .vector_logic(LogicBinaryOpI32::BitOr, fill)
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit()
            };
        let (src_start, dst_start) = if left { (1, 0) } else { (0, 1) };
        copy_dm_span::<i32, Chips, Experts, m![Rows], m![1 # 2]>(
            device,
            &flat_in,
            &mut flat_out,
            src_start,
            dst_start,
            Rows::SIZE - 1,
        );
        let repacked: DmTensor<i32, Chips, Cluster, m![Experts # 256], m![Rows / 2, Rows % 2]> =
            device
                .main
                .begin(flat_out.view())
                .fetch::<m![Rows], m![1 # 2]>()
                .collect::<m![Rows], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
                .commit_trim::<m![Rows % 2]>()
                .commit();
        // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
        unsafe { repacked.reshape() }
    } else if const { STEP < 8 } {
        let out = fill_packed(device, src, fill);
        // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
        let src_p: DmTensorView<
            '_,
            i32,
            Chips,
            Cluster,
            m![Experts # 256],
            m![Rows / 2, Rows % 2],
        > = unsafe { src.view().reshape() };
        // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
        let mut out_p: DmTensor<i32, Chips, Cluster, m![Experts # 256], m![Rows / 2, Rows % 2]> =
            unsafe { out.reshape() };
        let (src_start, dst_start) = if left { (STEP / 2, 0) } else { (0, STEP / 2) };
        copy_dm_span::<i32, Chips, Experts, m![Rows / 2], m![Rows % 2]>(
            device,
            &src_p,
            &mut out_p,
            src_start,
            dst_start,
            Rows::SIZE / 2 - STEP / 2,
        );
        // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
        unsafe { out_p.reshape() }
    } else {
        let mut out = fill_packed(device, src, fill);
        let (src_start, dst_start) = if left { (STEP / 8, 0) } else { (0, STEP / 8) };
        copy_dm_span::<i32, Chips, Experts, m![Rows / 8], m![Rows % 8]>(
            device,
            &src.view(),
            &mut out,
            src_start,
            dst_start,
            Rows::SIZE / 8 - STEP / 8,
        );
        out
    }
}

fn compact_keys_to_waves<
    Rows: AxisName,
    Hidden: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
>(
    device: &mut Device,
    keys: &ExpertPacked<i32, Experts, Rows, Chips>,
    ranks_dm: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> (
    ExpertPacked<i32, Experts, Rows, Chips>,
    ExpertPacked<i32, Experts, Rows, Chips>,
    ExpertPair<i32, Experts, Chips>,
) {
    let hit: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(NOT_MATCHED, 1))
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    fn prefix_step<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
        device: &mut Device,
        ps: ExpertPacked<i32, Experts, Rows, Chips>,
    ) -> ExpertPacked<i32, Experts, Rows, Chips> {
        if const { STEP >= Rows::SIZE } {
            return ps;
        }
        let shifted = shift_packed::<Rows, Experts, Chips, STEP>(device, &ps, 0, false);
        let sh_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(shifted.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        device
            .main
            .begin(ps.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &sh_vrf)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit()
    }

    let mut ps = device
        .main
        .begin(hit.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    ps = prefix_step::<Rows, Experts, Chips, 1>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 2>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 4>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 8>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 16>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 32>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 64>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 128>(device, ps);
    ps = prefix_step::<Rows, Experts, Chips, 256>(device, ps);

    let counts: ExpertRow<i32, Experts, Chips> = device
        .main
        .begin(ps.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
        .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let waves_pair: ExpertPair<i32, Experts, Chips> = device
        .main
        .begin(counts.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, const { (Wave::SIZE - 1) as i32 })
        .vector_fxp(
            FxpBinaryOp::LogicRightShift,
            const { Wave::SIZE.ilog2() as i32 },
        )
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();

    let hit_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(hit.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let excl: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(ps.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &hit_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let excl_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(excl.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();

    let iota: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(ranks_dm.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LogicRightShift, 8)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { (Rows::SIZE - 1) as i32 },
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let raw_sh: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(iota.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &excl_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let sh_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(raw_sh.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let shifted_keys: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 9)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let packed_active: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(shifted_keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, &sh_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let packed_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(packed_active.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let mut state: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &packed_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    fn butterfly_step<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
        device: &mut Device,
        state: ExpertPacked<i32, Experts, Rows, Chips>,
    ) -> ExpertPacked<i32, Experts, Rows, Chips> {
        if const { STEP >= Rows::SIZE } {
            return state;
        }
        let bit: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(state.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(
                LogicBinaryOpI32::BitAnd,
                Branched::imm(MATCHED, 0).imm(NOT_MATCHED, STEP as i32),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let state_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(state.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let move_state: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(bit.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &state_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let stay_state: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(bit.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Equal(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(
                LogicBinaryOpI32::BitOr,
                Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &state_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let moved_state = shift_packed::<Rows, Experts, Chips, STEP>(device, &move_state, -1, true);
        let mv_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(moved_state.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        device
            .main
            .begin(stay_state.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, &mv_vrf)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit()
    }

    state = butterfly_step::<Rows, Experts, Chips, 1>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 2>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 4>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 8>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 16>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 32>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 64>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 128>(device, state);
    state = butterfly_step::<Rows, Experts, Chips, 256>(device, state);

    let val: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 9)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let row_bytes = const { (Hidden::SIZE * size_of::<bf16>()) as i32 };
    let trash_base =
        const { ((Rows::SIZE * TopK::SIZE) * (Hidden::SIZE * size_of::<bf16>())) as i32 };

    let raw_row: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(val.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LogicRightShift, 8)
        .vector_fxp_with_mode(
            FxpBinaryOp::SubFxp,
            BinaryArgMode::Mode10,
            const { (Rows::SIZE - 1) as i32 },
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let raw_row_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(raw_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let src_row: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(val.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &raw_row_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let slot_base: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(src_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, const { TopK::SIZE as i32 })
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let slot_base_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(slot_base.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let scatter_active: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(val.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0xFF)
        .vector_fxp(FxpBinaryOp::AddFxp, &slot_base_vrf)
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let scatter_active_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(scatter_active.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();

    let trash_vec: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(iota.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, const { (Wave::SIZE - 1) as i32 })
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
        .vector_fxp(FxpBinaryOp::AddFxp, trash_base)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let trash_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(trash_vec.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();

    let kept_active: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(val.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &scatter_active_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let kept_active_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(kept_active.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let kept_trash: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(val.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Less(0),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(
            LogicBinaryOpI32::BitOr,
            Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &trash_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let scatter_dm: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(kept_trash.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, &kept_active_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    (src_row, scatter_dm, waves_pair)
}

fn combine_topk<Rows: AxisName, Hidden: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    slot_out: &HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
    weights: &HbmTensor<f32, Chips, m![Rows, TopK, 1 # 2]>,
    live_rows: usize,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    type CombineCluster = m![CombineRows / 16];
    type CombineSlices<H> = m![CombineRows % 16, H / ({ Fc<H> })];
    // SAFETY: `PaddedBlocks * CombineRows * TopK == SlotCap::SIZE`.
    let slots = unsafe {
        slot_out
            .view()
            .reshape::<Chips, m![{ Pb<Rows> }, CombineRows, TopK, Hidden]>()
    };
    let max_blocks = Rows::SIZE / CombineRows::SIZE;
    let live_blocks = live_rows.div_ceil(CombineRows::SIZE).clamp(1, max_blocks);
    // SAFETY: `Rows` is a multiple of `CombineRows`, and dense `2` enables contiguous HBM reads.
    let w_blocks = unsafe {
        weights
            .view()
            .reshape::<Chips, m![Rows / CombineRows, CombineRows, TopK, 2]>()
    };
    let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
    let w_all_dm: DmTensor<
        f32,
        Chips,
        CombineCluster,
        m![CombineRows % 16, 16],
        m![Rows / CombineRows, TopK, 2],
    > = w_blocks.to_dm(&mut device.tdma);
    // SAFETY: Every feature slice holds the same row weights; odd lanes are unused padding.
    let w_all_dm: DmTensor<
        f32,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![Rows / CombineRows, TopK, 1 # 2],
    > = unsafe { w_all_dm.reshape() };

    let load_slots = |device: &mut Device,
                      blk: usize,
                      dst: &mut DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![TopK, Hidden % ({ Fc<Hidden> })],
    >| {
        slots
            .tile::<m![{ Pb<Rows> }], 1, m![
                { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                CombineRows,
                TopK,
                Hidden
            ]>(blk)
            .to_dm_view(&mut device.tdma, dst.view_mut());
    };

    let reduce_block = |device: &mut Device,
                        blk: usize,
                        s_dm: &DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![TopK, Hidden % ({ Fc<Hidden> })],
    >|
     -> DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![Hidden % ({ Fc<Hidden> })],
    > {
        let w_vrf: VrfTensor<f32, Chips, CombineCluster, CombineSlices<Hidden>, m![TopK, 1 # 8]> =
            device
                .sub
                .begin(w_all_dm.view().tile::<m![Rows / CombineRows], 1, m![
                    Rows / CombineRows = 1 # (Rows / CombineRows),
                    TopK,
                    1 # 2
                ]>(blk))
                .fetch::<m![TopK], m![1 # 2]>()
                .collect::<m![TopK], m![1 # 8]>()
                .to_vrf();

        device
            .main
            .begin(s_dm.view())
            .fetch::<m![Hidden % ({ Fc<Hidden> }) / 16, TopK], m![Hidden % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Hidden % ({ Fc<Hidden> }) / 16, TopK, Hidden % 16 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Hidden % ({ Fc<Hidden> }) / 16, TopK, Hidden % 16 / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
            .vector_intra_slice_reduce::<
                TopK,
                m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8, Hidden % 8 / 4],
                m![Hidden % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8], m![Hidden % 8]>()
            .vector_final()
            .cast::<bf16, m![Hidden % 8 # 16]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit()
    };

    let store_block =
        |device: &mut Device,
         blk: usize,
         reduced: &DmTensor<
            bf16,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![Hidden % ({ Fc<Hidden> })],
        >,
         output: &mut HbmTensor<bf16, Chips, m![Rows, Hidden]>| {
            // SAFETY: `Rows` splits into `Rows / CombineRows` contiguous blocks of `CombineRows`.
            let out_blocks = unsafe {
                output
                    .view_mut()
                    .reshape::<Chips, m![Rows / CombineRows, CombineRows, Hidden]>()
            };
            reduced.view().to_hbm_view(
                &mut device.tdma,
                out_blocks.tile::<m![Rows / CombineRows], 1, m![
                    Rows / CombineRows = 1 #{!} (Rows / CombineRows),
                    CombineRows,
                    Hidden
                ]>(blk),
            );
        };

    let mut s_a: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![TopK, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();
    let mut s_b: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![TopK, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();

    if const { Rows::SIZE / CombineRows::SIZE >= 2 }
        && live_blocks >= 2
        && live_blocks.is_multiple_of(2)
    {
        load_slots(device, 0, &mut s_a);
        for pair in 0..(live_blocks / 2) {
            let b0 = 2 * pair;
            let b1 = 2 * pair + 1;
            load_slots(device, b1, &mut s_b);
            let r0 = reduce_block(device, b0, &s_a);
            store_block(device, b0, &r0, &mut output);
            if b1 + 1 < live_blocks {
                load_slots(device, b1 + 1, &mut s_a);
            }
            let r1 = reduce_block(device, b1, &s_b);
            store_block(device, b1, &r1, &mut output);
        }
    } else {
        for blk in 0..live_blocks {
            load_slots(device, blk, &mut s_a);
            let r = reduce_block(device, blk, &s_a);
            store_block(device, blk, &r, &mut output);
        }
    }

    output
}
