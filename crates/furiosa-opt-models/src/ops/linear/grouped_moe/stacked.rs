//! Stacked-weight batched SwiGLU mixture-of-experts leaf with DM-resident fusion and FP8 E4M3 weights.
//!
//! - Compacts active tokens per expert across slices in parallel, loads each active expert's packed
//!   FP8 weights once for all its waves, gathers activations directly into `gate_up`'s slice layout,
//!   fuses `gate_up -> SwiGlu -> down` in DM with on-chip switch broadcast, and scatters 256-B bursts.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::BitReq::{Ignore, One, Zero};
use furiosa_opt_std::prelude::*;

use crate::load::Load;
use crate::ops::linear::kernel::Rounded;
use crate::ops::routing::Routes;
use crate::ops::swiglu::Term;
use crate::ops::vector::{Quantization, Silu as _};
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::Value;
use crate::{Module, Op};

type Cluster = m![1 # 2];

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

axes![
    RowHalves = 2,
    CombineRows = 64,
    CombinePair = 2,
    FeatureParts = 16,
    ClusterHalf = 2,
    SuperGroup = 8,
    PairGroup = 16,
    Live1Lane = 8
];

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
struct CombineBlock<R>(PhantomData<R>);

impl<R: AxisName> AxisName for CombineBlock<R> {
    const NAME: Ident = Ident::new("CombineBlock");
    const SIZE: usize = {
        assert!(R::SIZE >= 32 && R::SIZE.is_multiple_of(32));
        if R::SIZE >= CombineRows::SIZE {
            CombineRows::SIZE
        } else {
            R::SIZE
        }
    };
}

type Cb<R> = Symbol<CombineBlock<R>>;

#[derive(Clone, Debug)]
struct PaddedBlocks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for PaddedBlocks<R> {
    const NAME: Ident = Ident::new("PaddedBlocks");
    const SIZE: usize = {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(CombineBlock::<R>::SIZE));
        R::SIZE / CombineBlock::<R>::SIZE + 1
    };
}

#[derive(Clone, Debug)]
struct SlotCap<R, K>(PhantomData<(R, K)>);

impl<R: AxisName, K: AxisName> AxisName for SlotCap<R, K> {
    const NAME: Ident = Ident::new("SlotCap");
    const SIZE: usize = PaddedBlocks::<R>::SIZE * CombineBlock::<R>::SIZE * K::SIZE;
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
pub struct Half<X>(PhantomData<X>);

impl<X: AxisName> AxisName for Half<X> {
    const NAME: Ident = Ident::new("Half");
    const SIZE: usize = {
        assert!(X::SIZE >= 2 && X::SIZE.is_multiple_of(2));
        X::SIZE / 2
    };
}

#[derive(Clone, Debug)]
pub struct GuBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for GuBlock<H, I> {
    const NAME: Ident = Ident::new("GuBlock");
    const SIZE: usize = {
        let parts = H::SIZE / 32;
        assert!(
            H::SIZE >= 64
                && H::SIZE.is_multiple_of(32)
                && parts <= 256
                && 256usize.is_multiple_of(parts)
        );
        let blocks = 256 / parts;
        assert!(I::SIZE.is_multiple_of(blocks * 16));
        I::SIZE / blocks
    };
}

#[derive(Clone, Debug)]
pub struct GuReducePad<I>(PhantomData<I>);

impl<I: AxisName> AxisName for GuReducePad<I> {
    const NAME: Ident = Ident::new("GuReducePad");
    const SIZE: usize = {
        let active = I::SIZE / 16;
        assert!(active > 0 && 256usize.is_multiple_of(active));
        256 / active
    };
}

#[derive(Clone, Debug)]
pub struct DownI16<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownI16<I> {
    const NAME: Ident = Ident::new("DownI16");
    const SIZE: usize = {
        assert!(
            I::SIZE >= 16 && I::SIZE.is_multiple_of(16) && 256usize.is_multiple_of(I::SIZE / 16)
        );
        I::SIZE / 16
    };
}

#[derive(Clone, Debug)]
pub struct DownHParts<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownHParts<I> {
    const NAME: Ident = Ident::new("DownHParts");
    const SIZE: usize = 256 / DownI16::<I>::SIZE;
}

#[derive(Clone, Debug)]
pub struct DownHBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for DownHBlock<H, I> {
    const NAME: Ident = Ident::new("DownHBlock");
    const SIZE: usize = {
        let parts = DownHParts::<I>::SIZE;
        assert!(H::SIZE >= parts * 16 && H::SIZE.is_multiple_of(parts * 16));
        H::SIZE / parts
    };
}

#[derive(Clone, Debug)]
pub struct DownIdle<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for DownIdle<I, W> {
    const NAME: Ident = Ident::new("DownIdle");
    const SIZE: usize = {
        let wg = W::SIZE / 8;
        let i16 = DownI16::<I>::SIZE;
        assert!(W::SIZE >= 8 && W::SIZE.is_multiple_of(8) && i16.is_multiple_of(wg));
        i16 / wg
    };
}

#[derive(Clone, Debug)]
pub struct DownGrpIdle<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for DownGrpIdle<I, W> {
    const NAME: Ident = Ident::new("DownGrpIdle");
    const SIZE: usize = {
        let wg = W::SIZE / 8;
        let i16 = DownI16::<I>::SIZE;
        assert!(
            W::SIZE >= 8 && W::SIZE.is_multiple_of(8) && i16.is_multiple_of(SuperGroup::SIZE * wg)
        );
        i16 / (SuperGroup::SIZE * wg)
    };
}

#[derive(Clone, Debug)]
pub struct WgBatch<I, W>(PhantomData<(I, W)>);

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
pub struct WgSteps<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for WgSteps<I, W> {
    const NAME: Ident = Ident::new("WgSteps");
    const SIZE: usize = (SuperGroup::SIZE * W::SIZE) / WgBatch::<I, W>::SIZE;
}

type Wgb<I, W> = Symbol<WgBatch<I, W>>;
type Wgs<I, W> = Symbol<WgSteps<I, W>>;

type Mw<R, W> = Symbol<MaxWaves<R, W>>;
type Pb<R> = Symbol<PaddedBlocks<R>>;
type Sc<R, K> = Symbol<SlotCap<R, K>>;
type Fc<H> = Symbol<FeatureChunk<H>>;
type Gb<H, I> = Symbol<GuBlock<H, I>>;
type Gp<I> = Symbol<GuReducePad<I>>;
type Di16<I> = Symbol<DownI16<I>>;
type Dhp<I> = Symbol<DownHParts<I>>;
type Dhb<H, I> = Symbol<DownHBlock<H, I>>;
type Di<I, W> = Symbol<DownIdle<I, W>>;
type Dgi<I, W> = Symbol<DownGrpIdle<I, W>>;
type BothClusters = m![2];
type ExpCluster<E> = m![E % PairGroup / SuperGroup];

#[derive(Clone, Debug)]
struct GuCopyParts<H>(PhantomData<H>);

impl<H: AxisName> AxisName for GuCopyParts<H> {
    const NAME: Ident = Ident::new("GuCopyParts");
    const SIZE: usize = H::SIZE / 32;
}

type Gcp<H> = Symbol<GuCopyParts<H>>;

type GuSlices<H, I> = m![I / ({ Gb<H, I> }), H / 32];
type GuScaleCopySlices<H, I> = m![I / ({ Gb<H, I> }), { Gcp<H> }];
type GuKept<H, I> = m![I / ({ Gb<H, I> }), I % ({ Gb<H, I> }) / 16, 1 # ({ Gp<I> })];
type DownSlices<H, I> = m![H / ({ Dhb<H, I> }), I / 16];
type DownOutSlices<H, I, W> = m![H / ({ Dhb<H, I> }), W / 8, 1 # ({ Di<I, W> })];
type DownOutGrpSlices<E, H, I, W> = m![
    H / ({ Dhb<H, I> }),
    E % SuperGroup,
    W / 8,
    1 # ({ Dgi<I, W> })
];

/// Stacked FP8 E4M3 `gate_up` layout: expert-outermost contiguous slice tiles (`8x8` W8A8 packets).
pub type GuPackets<E, H, I> = m![
    E,
    I / ({ Gb<H, I> }),
    H / 32,
    I % ({ Gb<H, I> }) / 16,
    Term,
    I % 16 / 8,
    H % 32 / 8,
    I % 8,
    H % 8
];

/// Stacked FP32 per-row scales for `gate_up`, expert-outermost for direct per-expert gather or preload.
pub type GuScaleLayout<E, I> = m![E, I / 16, Term, I % 16];

/// Stacked FP8 E4M3 `down` layout: expert-outermost contiguous slice tiles (`8x4` fetch packets).
pub type DownPackets<E, H, I> = m![
    E,
    H / ({ Dhb<H, I> }),
    I / 16,
    H % ({ Dhb<H, I> }) / 8,
    I % 16 / 4,
    H % 8,
    I % 4
];

/// Stacked FP32 per-row scales for `down`, expert-outermost for direct per-expert gather or preload.
pub type DownScaleLayout<E, H, I> = m![
    E,
    H / ({ Dhb<H, I> }),
    H % ({ Dhb<H, I> })
];

type CompactCl = Cluster;
type CompactSl<E> = m![E # 256];
type ExpertRow<D, E, C> = DmTensor<D, C, CompactCl, CompactSl<E>, m![1 # 8]>;
type ExpertRowOp<D, E, C> = VrfTensor<D, C, CompactCl, CompactSl<E>, m![1 # 8]>;
type ExpertPair<D, E, C> = DmTensor<D, C, CompactCl, CompactSl<E>, m![1 # 2]>;
type ExpertPacked<D, E, R, C> = DmTensor<D, C, CompactCl, CompactSl<E>, m![R / 8, R % 8]>;
type ExpertPackedOp<D, E, R, C> = VrfTensor<D, C, CompactCl, CompactSl<E>, m![R / 8, R % 8]>;
type ExpertHalfVec<D, E, R, C> =
    DmTensor<D, C, CompactCl, CompactSl<E>, m![{ Symbol<HalfRowsVecs<R>> }, 8]>;
type ExpertHalfVecOp<D, E, R, C> =
    VrfTensor<D, C, CompactCl, CompactSl<E>, m![{ Symbol<HalfRowsVecs<R>> }, 8]>;
type Hrv<R> = Symbol<HalfRowsVecs<R>>;

type StackedShape<R, H, I, E, K, W, C> = PhantomData<fn() -> (R, H, I, E, K, W, C)>;
type Fp8Shape<E, H, I, C> = PhantomData<fn() -> (E, H, I, C)>;

/// Packed stacked FP8 E4M3 expert weights and per-row FP32 scales.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(GuCodes, GuScales, DownCodes, DownScales))]
pub struct StackedFp8<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M = Chip,
    GuCodes = HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>,
    GuScales = HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>,
    DownCodes = HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>,
    DownScales = HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>,
    const BLOCKED: bool = false,
> {
    pub gate_up_codes: GuCodes,
    pub gate_up_scales: GuScales,
    pub down_codes: DownCodes,
    pub down_scales: DownScales,
    shape: Fp8Shape<Experts, Hidden, Intermediate, Chips>,
}

impl<
    Experts: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Chips: M,
    GuCodes,
    GuScales,
    DownCodes,
    DownScales,
    const BLOCKED: bool,
>
    StackedFp8<
        Experts,
        Hidden,
        Intermediate,
        Chips,
        GuCodes,
        GuScales,
        DownCodes,
        DownScales,
        BLOCKED,
    >
{
    pub const fn new(
        gate_up_codes: GuCodes,
        gate_up_scales: GuScales,
        down_codes: DownCodes,
        down_scales: DownScales,
    ) -> Self {
        Self {
            gate_up_codes,
            gate_up_scales,
            down_codes,
            down_scales,
            shape: PhantomData,
        }
    }
}

/// Repack `[Chips, E, Term(2), I, H]` FP8 E4M3 weights into [`GuPackets`] in parallel.
pub fn pack_gate_up_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { GuPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    let gu_block = GuBlock::<H, I>::SIZE;
    let gu_blocks = I::SIZE / gu_block;
    let h32s = H::SIZE / 32;
    let sub_i16s = gu_block / 16;
    let exp_elems = 2 * I::SIZE * H::SIZE;
    let total_exps = Chips::SIZE * E::SIZE;
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_exp: usize| {
        for (local, exp_dst) in dst_slice.chunks_exact_mut(exp_elems).enumerate() {
            let src_base = (start_exp + local) * exp_elems;
            let mut out = 0usize;
            for blk_i in 0..gu_blocks {
                for h32 in 0..h32s {
                    for sub_i16 in 0..sub_i16s {
                        for term in 0..2 {
                            for i16_8 in 0..2 {
                                for h8_blk in 0..4 {
                                    for i8 in 0..8 {
                                        let i = blk_i * gu_block + sub_i16 * 16 + i16_8 * 8 + i8;
                                        let h = h32 * 32 + h8_blk * 8;
                                        let s = src_base + (term * I::SIZE + i) * H::SIZE + h;
                                        exp_dst[out..out + 8].copy_from_slice(&src[s..s + 8]);
                                        out += 8;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_exps >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_exps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * exp_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, Term(2), I]` FP32 scales into [`GuScaleLayout`].
pub fn pack_gate_up_scales<E: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { GuScaleLayout<E, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE;
    assert_eq!(src.len(), total);
    let i16s = I::SIZE / 16;
    let mut dst = Vec::with_capacity(total);
    for chip in 0..Chips::SIZE {
        for e in 0..E::SIZE {
            let base = (chip * E::SIZE + e) * 2 * I::SIZE;
            for i16 in 0..i16s {
                let i_base = i16 * 16;
                for term in 0..2 {
                    let s = base + term * I::SIZE + i_base;
                    dst.extend_from_slice(&src[s..s + 16]);
                }
            }
        }
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H, I]` FP8 E4M3 weights into [`DownPackets`] in parallel.
pub fn pack_down_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { DownPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE * I::SIZE;
    assert_eq!(src.len(), total);
    let i16s = DownI16::<I>::SIZE;
    let h_parts = DownHParts::<I>::SIZE;
    let h_block = DownHBlock::<H, I>::SIZE;
    let h8_blks = h_block / 8;
    let exp_elems = H::SIZE * I::SIZE;
    let total_exps = Chips::SIZE * E::SIZE;
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_exp: usize| {
        for (local, exp_dst) in dst_slice.chunks_exact_mut(exp_elems).enumerate() {
            let src_base = (start_exp + local) * exp_elems;
            let mut out = 0usize;
            for h_blk in 0..h_parts {
                for i16 in 0..i16s {
                    for h8_blk in 0..h8_blks {
                        for i4 in 0..4 {
                            for h8 in 0..8 {
                                let h = h_blk * h_block + h8_blk * 8 + h8;
                                let i = i16 * 16 + i4 * 4;
                                let s = src_base + h * I::SIZE + i;
                                exp_dst[out..out + 4].copy_from_slice(&src[s..s + 4]);
                                out += 4;
                            }
                        }
                    }
                }
            }
        }
    };

    if total >= (2 << 20) && total_exps >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_exps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * exp_elems).enumerate() {
                let start = t * per;
                scope.spawn(move || pack_range(slice, start));
            }
        });
    } else {
        pack_range(&mut dst, 0);
    }
    HostTensor::from_vec(dst)
}

/// Repack `[Chips, E, H]` FP32 scales into [`DownScaleLayout`].
pub fn pack_down_scales<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f32],
) -> HostTensor<f32, m![{ Chips }, { DownScaleLayout<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    HostTensor::from_vec(src.to_vec())
}

#[derive(DeviceSend, Load, Residency)]
#[residency(children(Weights, LocalIds, RowRanks))]
pub struct StackedSwiGlu<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M = Chip,
    Weights = StackedFp8<Experts, Hidden, Intermediate, Chips>,
    LocalIds = HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    RowRanks = HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
> {
    pub weights: Weights,
    pub local_ids: LocalIds,
    pub row_ranks: RowRanks,
    shape: StackedShape<Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>,
}

impl<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
    Weights,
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
        Weights,
        LocalIds,
        RowRanks,
    >
{
    pub const fn new(weights: Weights, local_ids: LocalIds, row_ranks: RowRanks) -> Self {
        Self {
            weights,
            local_ids,
            row_ranks,
            shape: PhantomData,
        }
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
    !Op<(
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
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
{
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
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    >
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        (x, routes): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main),
                "StackedSwiGlu executes on Main"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma),
                "StackedSwiGlu requires Transfer::Noop or Transfer::Tdma"
            );
            assert!(
                matches!(QUANT, Quant::Fp8 | Quant::Bf16 | Quant::Inherit),
                "StackedSwiGlu requires Quant::Fp8, Quant::Bf16, or Quant::Inherit"
            );
        }
        self.run(device, x, routes, None, None)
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
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
>
    crate::Module<
        (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
        PlainEnvArg,
        &mut (),
    >
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
        ),
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>>::default(),
            state,
            input,
        )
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
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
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
        self.run(device, x, routes, None, Some(*live))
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
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, live), routes, residual): (
            &(HbmTensor<bf16, Chips, m![Rows, Hidden]>, &Value<Chips>),
            &Routes<Rows, TopK, Chips>,
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        ),
    ) -> Self::Output {
        self.run(device, x, routes, Some(residual), Some(*live))
    }
}

axes![SmallMoeRows = 64];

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
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    fn forward_small_padded<P: AxisName>(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![P, Hidden]>,
        live: &Value<Chips>,
        routes: &Routes<P, TopK, Chips>,
        residual: &HbmTensor<bf16, Chips, m![P, Hidden]>,
    ) -> crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>> {
        if const {
            P::SIZE >= 32
                && P::SIZE <= SmallMoeRows::SIZE
                && P::SIZE.is_power_of_two()
                && Rows::SIZE.is_multiple_of(P::SIZE)
        } {
            return crate::tensor::live::Small(self.run_for::<P>(
                device,
                x,
                routes,
                Some(residual),
                Some(live),
            ));
        }
        const {
            assert!(P::SIZE <= SmallMoeRows::SIZE && SmallMoeRows::SIZE <= Rows::SIZE);
        }
        if const { P::SIZE == SmallMoeRows::SIZE } {
            crate::tensor::live::Small(self.run_for::<P>(
                device,
                x,
                routes,
                Some(residual),
                Some(live),
            ))
        } else {
            let x_pad: HbmTensor<bf16, Chips, m![SmallMoeRows, Hidden]> = HbmTensor::new();
            let mut x_dst: HbmTensor<bf16, Chips, m![P # SmallMoeRows, Hidden]> =
                unsafe { x_pad.reshape() };
            x.view().to_hbm_view(&mut device.tdma, x_dst.view_mut());
            let x_64: HbmTensor<bf16, Chips, m![SmallMoeRows, Hidden]> = unsafe { x_dst.reshape() };

            let res_pad: HbmTensor<bf16, Chips, m![SmallMoeRows, Hidden]> = HbmTensor::new();
            let mut res_dst: HbmTensor<bf16, Chips, m![P # SmallMoeRows, Hidden]> =
                unsafe { res_pad.reshape() };
            residual
                .view()
                .to_hbm_view(&mut device.tdma, res_dst.view_mut());
            let res_64: HbmTensor<bf16, Chips, m![SmallMoeRows, Hidden]> =
                unsafe { res_dst.reshape() };

            let idx_pad: HbmTensor<i32, Chips, m![SmallMoeRows, TopK, 1 # 2]> = HbmTensor::new();
            let mut idx_dst: HbmTensor<i32, Chips, m![P # SmallMoeRows, TopK, 1 # 2]> =
                unsafe { idx_pad.reshape() };
            routes
                .indices
                .view()
                .to_hbm_view(&mut device.tdma, idx_dst.view_mut());
            let w_pad: HbmTensor<f32, Chips, m![SmallMoeRows, TopK, 1 # 2]> = HbmTensor::new();
            let mut w_dst: HbmTensor<f32, Chips, m![P # SmallMoeRows, TopK, 1 # 2]> =
                unsafe { w_pad.reshape() };
            routes
                .weights
                .view()
                .to_hbm_view(&mut device.tdma, w_dst.view_mut());
            let routes_64: Routes<SmallMoeRows, TopK, Chips> = Routes {
                indices: unsafe { idx_dst.reshape() },
                weights: unsafe { w_dst.reshape() },
            };

            let out_64 =
                self.run_for::<SmallMoeRows>(device, &x_64, &routes_64, Some(&res_64), Some(live));
            let out_p: HbmTensor<bf16, Chips, m![P, Hidden]> = unsafe {
                let pad: HbmTensor<bf16, Chips, m![P # SmallMoeRows, Hidden]> =
                    out_64.view().alias();
                pad.view().alias()
            };
            let mut owned: HbmTensor<bf16, Chips, m![P, Hidden]> = HbmTensor::new();
            out_p.view().to_hbm_view(&mut device.tdma, owned.view_mut());
            crate::tensor::live::Small(owned)
        }
    }
}

impl<
    Rows: AxisName,
    P: AxisName,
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
        &(
            crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
            &Value<Chips>,
        ),
        &Routes<P, TopK, Chips>,
        &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, live), routes, residual): (
            &(
                crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
                &Value<Chips>,
            ),
            &Routes<P, TopK, Chips>,
            &crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
        ),
    ) -> Self::Output {
        self.forward_small_padded(device, &x.0, live, routes, &residual.0)
    }
}

impl<
    Rows: AxisName,
    P: AxisName,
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
        &(
            crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
            &Value<Chips>,
        ),
        &Routes<P, TopK, Chips>,
        &HbmTensor<bf16, Chips, m![P, Hidden]>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>;

    fn forward(
        &self,
        device: &mut Device,
        ((x, live), routes, residual): (
            &(
                crate::tensor::live::Small<HbmTensor<bf16, Chips, m![P, Hidden]>>,
                &Value<Chips>,
            ),
            &Routes<P, TopK, Chips>,
            &HbmTensor<bf16, Chips, m![P, Hidden]>,
        ),
    ) -> Self::Output {
        self.forward_small_padded(device, &x.0, live, routes, residual)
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
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    )>
    for StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, routes, residual): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        ),
    ) -> Self::Output {
        self.run(device, x, routes, Some(residual), None)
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
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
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
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        (x, routes, residual, live_rows): (
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Routes<Rows, TopK, Chips>,
            &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
            &Value<Chips>,
        ),
    ) -> Self::Output {
        let slot_out = self.run_slot_out(device, x, routes, Some(live_rows));
        combine_topk::<Rows, Hidden, TopK, Chips>(
            device,
            &slot_out,
            &routes.weights,
            Some(residual),
            self.row_ranks.borrow(),
            Some(live_rows),
        )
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
    StackedSwiGlu<
        Rows,
        Hidden,
        Intermediate,
        Experts,
        TopK,
        Wave,
        Chips,
        StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>,
        LocalIds,
        RowRanks,
    >
where
    GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
    GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
    DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
    DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
    LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
    RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>,
{
    fn run(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        routes: &Routes<Rows, TopK, Chips>,
        residual: Option<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
        live_rows: Option<&Value<Chips>>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
        let slot_out = self.run_slot_out(device, x, routes, live_rows);
        combine_topk::<Rows, Hidden, TopK, Chips>(
            device,
            &slot_out,
            &routes.weights,
            residual,
            self.row_ranks.borrow(),
            live_rows,
        )
    }

    pub(crate) fn run_for<ExecRows: AxisName>(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![ExecRows, Hidden]>,
        routes: &Routes<ExecRows, TopK, Chips>,
        residual: Option<&HbmTensor<bf16, Chips, m![ExecRows, Hidden]>>,
        live_rows: Option<&Value<Chips>>,
    ) -> HbmTensor<bf16, Chips, m![ExecRows, Hidden]> {
        const {
            assert!(Rows::SIZE >= ExecRows::SIZE && Rows::SIZE.is_multiple_of(ExecRows::SIZE));
        }
        let ranks_src = self.row_ranks.borrow();
        // SAFETY: `Rows` splits into `Rows / ExecRows` blocks; the last block holds `[(ExecRows-1-r)<<8]`.
        let ranks_slice: HbmTensor<i32, Chips, m![ExecRows, 1 # 2]> = unsafe {
            ranks_src
                .view()
                .reshape::<Chips, m![Rows / ExecRows, ExecRows, 1 # 2]>()
                .tile::<m![Rows / ExecRows], 1, m![
                    Rows / ExecRows = 1 # (Rows / ExecRows),
                    ExecRows,
                    1 # 2
                ]>(Rows::SIZE / ExecRows::SIZE - 1)
                .alias()
        };
        let slot_out =
            run_slot_out_with::<ExecRows, Hidden, Intermediate, Experts, TopK, Wave, Chips>(
                device,
                self.weights.gate_up_codes.borrow(),
                self.weights.gate_up_scales.borrow(),
                self.weights.down_codes.borrow(),
                self.weights.down_scales.borrow(),
                self.local_ids.borrow(),
                &ranks_slice,
                x,
                routes,
                live_rows,
            );
        combine_topk::<ExecRows, Hidden, TopK, Chips>(
            device,
            &slot_out,
            &routes.weights,
            residual,
            &ranks_slice,
            live_rows,
        )
    }

    pub(crate) fn run_halves(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        routes: &Routes<Rows, TopK, Chips>,
        residual: Option<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<
                bf16,
                Chips,
                m![RowHalves, { Symbol<crate::tensor::parallel::Part<Rows, 4>> }, Hidden],
            >,
        ),
    ) {
        self.run_halves_live(device, x, routes, residual, None, on_half_ready);
    }

    pub(crate) fn run_halves_live(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        routes: &Routes<Rows, TopK, Chips>,
        residual: Option<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
        live_rows: Option<&Value<Chips>>,
        on_half_ready: impl FnMut(
            &mut Device,
            usize,
            &HbmTensor<
                bf16,
                Chips,
                m![RowHalves, { Symbol<crate::tensor::parallel::Part<Rows, 4>> }, Hidden],
            >,
        ),
    ) {
        let slot_out = self.run_slot_out(device, x, routes, live_rows);
        combine_topk_halves::<Rows, Hidden, TopK, Chips>(
            device,
            &slot_out,
            &routes.weights,
            residual,
            self.row_ranks.borrow(),
            live_rows,
            on_half_ready,
        );
    }

    fn run_slot_out(
        &self,
        device: &mut Device,
        x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        routes: &Routes<Rows, TopK, Chips>,
        live_rows: Option<&Value<Chips>>,
    ) -> HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]> {
        run_slot_out_with::<Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>(
            device,
            self.weights.gate_up_codes.borrow(),
            self.weights.gate_up_scales.borrow(),
            self.weights.down_codes.borrow(),
            self.weights.down_scales.borrow(),
            self.local_ids.borrow(),
            self.row_ranks.borrow(),
            x,
            routes,
            live_rows,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn run_slot_out_with<
    Rows: AxisName,
    Hidden: AxisName,
    Intermediate: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M + 'static,
>(
    device: &mut Device,
    gu_codes_all: &HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>,
    gu_scales_all: &HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>,
    down_codes_all: &HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>,
    down_scales_all: &HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
    x: &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    routes: &Routes<Rows, TopK, Chips>,
    live_rows: Option<&Value<Chips>>,
) -> HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]> {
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
                && Intermediate::SIZE <= 512
                && Intermediate::SIZE.is_multiple_of(32)
        );
        assert!(DownHBlock::<Hidden, Intermediate>::SIZE >= 16);
    }

    type WaveCluster = m![PairGroup / SuperGroup];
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
            H % 32 / 8,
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
            H % 32 / 8,
            I % 8,
            H % 8
        ],
    >;
    type GatherXGrpDm<E, H, W, C, Cl> = DmTensor<
        bf16,
        C,
        Cl,
        m![256 / (H / 256) / SuperGroup, H / 256, E % SuperGroup],
        m![W, H % 256],
    >;
    type BatchXDm<H, W, C, Cl> = DmTensor<bf16, C, Cl, m![256 / (H / 32), H / 32], m![W, H % 32]>;
    type BatchXF8GrpDm<E, H, I, W, C, Cl> =
        DmTensor<f8e4m3, C, Cl, GuSlices<H, I>, m![E % SuperGroup, W, H % 32]>;
    type BatchXF8Dm<H, I, W, C, Cl> = DmTensor<f8e4m3, C, Cl, GuSlices<H, I>, m![W, H % 32]>;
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
            I % 16 / 4,
            H % 8,
            I % 4
        ],
    >;
    type DownCodesDm<H, I, C, Cl> = DmTensor<
        f8e4m3,
        C,
        Cl,
        DownSlices<H, I>,
        m![H % ({ Dhb<H, I> }) / 8, I % 16 / 4, H % 8, I % 4],
    >;
    type GuOutRawGrpDm<E, H, I, W, C, Cl> = DmTensor<
        f32,
        C,
        Cl,
        GuKept<H, I>,
        m![E % SuperGroup, Term, I % 16 / 8, W / 8, I % 8, W % 8],
    >;
    type GuOutRawWgDm<H, I, W, C, Cl> = DmTensor<
        f32,
        C,
        Cl,
        GuKept<H, I>,
        m![
            { Wgs<I, W> },
            Term,
            I % 16 / 8,
            ({ Wgb<I, W> }) / 8,
            I % 8,
            ({ Wgb<I, W> }) % 8
        ],
    >;
    type GuOutDm<H, I, W, C, Cl> = DmTensor<bf16, C, Cl, GuKept<H, I>, m![Term, W, I % 16]>;
    type MidGrpDm<E, H, I, W, C, Cl> =
        DmTensor<bf16, C, Cl, GuKept<H, I>, m![E % SuperGroup, W, I % 16]>;
    type MidDm<H, I, W, C, Cl> = DmTensor<bf16, C, Cl, GuKept<H, I>, m![W, I % 16]>;
    type MidLocalGrpDm<E, H, I, W, C, Cl> =
        DmTensor<bf16, C, Cl, DownSlices<H, I>, m![E % SuperGroup, W, I % 16]>;
    type MidLocalDm<H, I, W, C, Cl> = DmTensor<bf16, C, Cl, DownSlices<H, I>, m![W, I % 16]>;
    type DownOutGrpDm<E, H, I, W, C, Cl> =
        DmTensor<bf16, C, Cl, DownOutGrpSlices<E, H, I, W>, m![W % 8, H % ({ Dhb<H, I> })]>;
    type DownOutDm<H, I, W, C, Cl> =
        DmTensor<bf16, C, Cl, DownOutSlices<H, I, W>, m![W % 8, H % ({ Dhb<H, I> })]>;

    type XTrf<H, I, W, C, Cl> =
        TrfTensor<f8e4m3, C, Cl, GuSlices<H, I>, m![W % 8], m![W / 8, H % 32]>;
    type GuScaleVrf<H, I, C, Cl> = VrfTensor<f32, C, Cl, GuKept<H, I>, m![Term, I % 16 / 8, I % 8]>;
    type GuActScaleVrf<H, I, W, C, Cl> = VrfTensor<f32, C, Cl, GuKept<H, I>, m![W / 8, W % 8]>;
    type MidTrf<H, I, W, C, Cl> =
        TrfTensor<bf16, C, Cl, DownSlices<H, I>, m![W % 8], m![W / 8, I % 16]>;
    type DownScaleVrf<H, I, W, C, Cl> =
        VrfTensor<f32, C, Cl, DownOutSlices<H, I, W>, m![H % ({ Dhb<H, I> }) / 8, H % 8]>;

    type UnpackedXGrpDm<E, H, I, W, C, Cl> =
        DmTensor<bf16, C, Cl, GuSlices<H, I>, m![W, H % 32 / 16, E % SuperGroup, H % 16]>;

    fn unpack_x_grp<
        Experts: AxisName,
        Hidden: AxisName,
        Intermediate: AxisName,
        Wave: AxisName,
        Chips: M,
        Cl: M,
    >(
        device: &mut Device,
        gathered: &GatherXGrpDm<Experts, Hidden, Wave, Chips, Cl>,
    ) -> UnpackedXGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl> {
        // SAFETY: `H % 256 == (H % 256 / 32, H % 32)` preserves contiguous slice layout.
        let split: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl,
            m![
                256 / (Hidden / 256) / SuperGroup,
                Hidden / 256,
                Experts % SuperGroup
            ],
            m![Wave, Hidden % 256 / 32, Hidden % 32],
        > = unsafe { gathered.view().reshape() };
        let unpacked: DmTensor<
            bf16,
            Chips,
            Cl,
            m![
                256 / (Hidden / 256) / SuperGroup,
                Hidden / 256,
                Hidden % 256 / 32
            ],
            m![Wave, Hidden % 32 / 16, Experts % SuperGroup, Hidden % 16],
        > = device
            .sub
            .begin(split)
            .fetch::<m![Wave, Hidden % 256 / 32, Hidden % 32 / 16], m![Hidden % 16]>()
            .switch::<m![
                256 / (Hidden / 256) / SuperGroup,
                Hidden / 256,
                Hidden % 256 / 32
            ], m![Wave, Hidden % 32 / 16, Experts % SuperGroup]>(
                SwitchConfig::InterTranspose {
                    slice1: SuperGroup::SIZE,
                    slice0: 1,
                    time0: 2,
                },
            )
            .collect::<m![Wave, Hidden % 32 / 16, Experts % SuperGroup], m![Hidden % 16]>()
            .commit_trim::<m![Hidden % 16]>()
            .commit();
        // SAFETY: `(H / 256, H % 256 / 32) == H / 32` and the outer replica spans `I / Gb`.
        unsafe { unpacked.reshape() }
    }

    fn quantize_unpacked_into<
        Experts: AxisName,
        Hidden: AxisName,
        Intermediate: AxisName,
        Wave: AxisName,
        Chips: M,
        Cl: M,
    >(
        device: &mut Device,
        unpacked: &UnpackedXGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        coded: &mut BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        scales_kept: &mut XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
    ) {
        let bx_view = unpacked.view();
        type GuQuant<E, H, I, W> = Quantization<
            m![E % SuperGroup, W, H % 32 / 8],
            m![E % SuperGroup, W, H % 32 / 4],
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
            .fetch::<m![Experts % SuperGroup, Wave, Hidden % 32 / 8], m![Hidden % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Experts % SuperGroup, Wave, Hidden % 32 / 8], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![Experts % SuperGroup, Wave, Hidden % 32 / 4], m![Hidden % 4]>(
            )
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_factors)
            .vector_widen_concat::<m![Experts % SuperGroup, Wave, Hidden % 32 / 8], m![Hidden % 8]>(
            )
            .vector_final()
            .cast::<f8e4m3, m![Hidden % 8 # 32]>()
            .commit_trim::<m![Hidden % 8]>()
            .commit_view(coded.view_mut());
        // SAFETY: `(Wave / 2, Wave % 2) == Wave`.
        let scales_flat: DmTensorView<
            '_,
            f32,
            Chips,
            Cl,
            GuScaleCopySlices<Hidden, Intermediate>,
            m![Experts % SuperGroup, Wave],
        > = unsafe { scales_rep.view().reshape() };
        scales_flat
            .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                Intermediate / ({ Gb<Hidden, Intermediate> }),
                { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
            ]>(0)
            .to_dm_view(&mut device.tdma, scales_kept.view_mut());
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
        gathered: &GatherXGrpDm<Experts, Hidden, Wave, Chips, Cl>,
        coded: &mut BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
        scales_kept: &mut XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
    ) {
        let unpacked =
            unpack_x_grp::<Experts, Hidden, Intermediate, Wave, Chips, Cl>(device, gathered);
        quantize_unpacked_into::<Experts, Hidden, Intermediate, Wave, Chips, Cl>(
            device,
            &unpacked,
            coded,
            scales_kept,
        );
    }

    fn load_x_f8_trf<Hidden: AxisName, Intermediate: AxisName, Wave: AxisName, Chips: M, Cl: M>(
        device: &mut Device,
        batch_x_f8_view: DmTensorView<
            '_,
            f8e4m3,
            Chips,
            Cl,
            GuSlices<Hidden, Intermediate>,
            m![Wave, Hidden % 32],
        >,
    ) -> XTrf<Hidden, Intermediate, Wave, Chips, Cl> {
        device
            .sub
            .begin(batch_x_f8_view)
            .fetch::<m![Wave % 8, Wave / 8], m![Hidden % 32]>()
            .collect::<m![Wave % 8, Wave / 8], m![Hidden % 32]>()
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
        act_scales_view: DmTensorView<'_, f32, Chips, Cl, GuKept<Hidden, Intermediate>, m![Wave]>,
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
                Hidden % 32 / 8,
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
                    Hidden % 32 / 8,
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .collect::<m![
                    (
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8
                    ),
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .contract_outer::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % 32 / 8,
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
                .vector_inter_slice_reduce::<
                    GuKept<Hidden, Intermediate>,
                    m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<
                    m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8, Wave % 8 / 4],
                    m![Wave % 4],
                >()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), gu_scale_vrf)
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), act_scale_vrf)
                .vector_widen_concat::<
                    m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8],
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

    fn contract_gu_raw_main<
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
                Hidden % 32 / 8,
                Intermediate % 8,
                Hidden % 8
            ],
        >,
        x_trf: &XTrf<Hidden, Intermediate, Wave, Chips, Cl>,
        out: DmTensorViewMut<'_, f32, Chips, Cl, GuKept<Hidden, Intermediate>, OutEl>,
    ) {
        device
                .main
                .begin(gu_codes_view)
                .fetch::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % 32 / 8,
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .collect::<m![
                    (
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8
                    ),
                    Intermediate % 8 / 4
                ], m![Intermediate % 4, Hidden % 8]>()
                .contract_outer::<m![
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % 32 / 8,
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
                .vector_inter_slice_reduce::<
                    GuKept<Hidden, Intermediate>,
                    m![Term, Intermediate % 16 / 8, Wave / 8, Intermediate % 8],
                >(InterSliceReduceOpF32::Add)
                .vector_final()
                .commit_trim::<m![Wave % 8]>()
                .commit_view(out);
    }

    fn load_mid_trf<Hidden: AxisName, Intermediate: AxisName, Wave: AxisName, Chips: M, Cl: M>(
        device: &mut Device,
        mid_local_view: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl,
            DownSlices<Hidden, Intermediate>,
            m![Wave, Intermediate % 16],
        >,
    ) -> MidTrf<Hidden, Intermediate, Wave, Chips, Cl> {
        device
            .sub
            .begin(mid_local_view)
            .fetch::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
            .collect::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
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
                Intermediate % 16 / 4,
                Hidden % 8,
                Intermediate % 4
            ],
        >,
        mid_trf: &MidTrf<Hidden, Intermediate, Wave, Chips, Cl>,
        down_scale_vrf: &DownScaleVrf<Hidden, Intermediate, Wave, Chips, Cl>,
        out: DmTensorViewMut<'_, bf16, Chips, Cl, DownOutSlices<Hidden, Intermediate, Wave>, OutEl>,
    ) {
        let down_sums = device
                .main
                .begin(down_codes_view)
                .fetch::<m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % 16 / 4,
                    Hidden % 8 / 4
                ], m![Hidden % 4, Intermediate % 4]>()
                .fetch_table_lookup::<bf16>()
                .collect::<m![
                    (Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Intermediate % 16 / 4),
                    Hidden % 8 / 4
                ], m![Hidden % 4, Intermediate % 4]>()
                .contract_outer::<m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % 16 / 4,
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

    fn spread_mid_grp_cl<
        Experts: AxisName,
        Hidden: AxisName,
        Intermediate: AxisName,
        Wave: AxisName,
        Chips: M,
        Cl: M,
    >(
        device: &mut Device,
        mid: &MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl>,
    ) -> MidLocalGrpDm<Experts, Hidden, Intermediate, Wave, Chips, Cl> {
        // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
        let mid_cl: DmTensorView<
            '_,
            bf16,
            Chips,
            Cl,
            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
            m![Experts % SuperGroup, Wave, Intermediate % 16],
        > = unsafe { mid.view().reshape() };
        let mut raw: DmTensor<
            bf16,
            Chips,
            Cl,
            m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
            m![Experts % SuperGroup, Wave, Intermediate % 16],
        > = DmTensor::new();
        mid_cl.to_dm_view(&mut device.tdma, raw.view_mut());
        // SAFETY: `256 / Di16 == DownHParts == H / Dhb`, matching `DownSlices`.
        unsafe { raw.reshape() }
    }

    let mut slot_out = HbmTensor::<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>::new();

    let live_rows_val: Option<usize> =
        live_rows.map(|live| live.view().to_spm(&mut device.tdma) as usize);
    let mut run_general = true;
    if const { Rows::SIZE <= 512 } {
        if let Some(live_val) = live_rows_val {
            if live_val == 1 {
                run_general = false;
                type PairCl = m![ClusterHalf];
                if const {
                    TopK::SIZE >= 2
                        && TopK::SIZE <= 8
                        && TopK::SIZE.is_multiple_of(2)
                        && DownI16::<Intermediate>::SIZE.is_multiple_of(TopK::SIZE / 2)
                        && (Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE)
                            <= i32::MAX as usize
                } {
                    let gu_exp_bytes = const { (2 * Intermediate::SIZE * Hidden::SIZE) as i32 };
                    let down_exp_bytes = const { (Hidden::SIZE * Intermediate::SIZE) as i32 };
                    let gs_exp_bytes = const { (2 * Intermediate::SIZE * size_of::<f32>()) as i32 };
                    let ds_exp_bytes = const { (Hidden::SIZE * size_of::<f32>()) as i32 };
                    // SAFETY: Dense `2` enables contiguous HBM reads; odd lanes are padding.
                    let idx0_raw: DmTensor<i32, Chips, Cluster, m![1 # 256], m![TopK, 2]> =
                        unsafe { routes.indices.view().reshape::<Chips, m![Rows, TopK, 2]>() }
                            .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 2]>(0)
                            .to_dm(&mut device.tdma);
                    // SAFETY: Odd lanes are unused padding (`1 # 2`).
                    let idx0_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![TopK, 1 # 2]> =
                        unsafe { idx0_raw.reshape() };
                    let idx0_p2: DmTensor<
                        i32,
                        Chips,
                        Cluster,
                        m![1 # 256],
                        m![TopK / 2, TopK % 2],
                    > = device
                        .main
                        .begin(idx0_dm.view())
                        .fetch::<m![TopK], m![1 # 2]>()
                        .collect::<m![TopK], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .transpose::<m![TopK / 2], m![TopK % 2 # 8]>()
                        .commit_trim::<m![TopK % 2]>()
                        .commit();
                    // SAFETY: `(TopK / 2, TopK % 2) == TopK`.
                    let idx0_vec: DmTensor<i32, Chips, Cluster, m![1 # 256], m![TopK]> =
                        unsafe { idx0_p2.reshape() };
                    let scale_idx0 = |device: &mut Device,
                                      stride: i32|
                     -> HbmTensor<i32, Chips, m![ClusterHalf, TopK / 2]> {
                        let offs: HbmTensor<i32, Chips, m![TopK]> = device
                            .main
                            .begin(idx0_vec.view())
                            .fetch::<m![1], m![TopK]>()
                            .collect::<m![1], m![TopK # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::MulInt, stride)
                            .vector_final()
                            .commit_trim::<m![TopK]>()
                            .commit::<m![TopK]>()
                            .to_hbm(&mut device.tdma);
                        // SAFETY: `ClusterHalf * (TopK / 2) == TopK`.
                        unsafe { offs.reshape() }
                    };
                    let gu_offs = scale_idx0(device, gu_exp_bytes);
                    let down_offs = scale_idx0(device, down_exp_bytes);
                    let gs_offs = scale_idx0(device, gs_exp_bytes);
                    let ds_offs = scale_idx0(device, ds_exp_bytes);

                    let gu_k: DmTensor<
                        f8e4m3,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![
                            TopK / 2,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ],
                    > = gu_codes_all
                        .view()
                        .gather::<m![Experts], m![
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Hidden / 32,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>()
                        .by_byte_offsets::<m![ClusterHalf, TopK / 2]>(&gu_offs)
                        .to_dm(&mut device.tdma);

                    let row0_raw: DmTensor<
                        bf16,
                        Chips,
                        PairCl,
                        m![256 / (Hidden / 32), Hidden / 32],
                        m![1, Hidden % 32],
                    > = x
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Hidden]>(0)
                        .to_dm(&mut device.tdma);
                    // SAFETY: `256 / (H / 32) == I / Gb` holds identical row-0 copies.
                    let row0_dm: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![1, Hidden % 32],
                    > = unsafe { row0_raw.view().reshape() };
                    let xs0_rep: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuScaleCopySlices<Hidden, Intermediate>,
                        m![1 # 8],
                    > = device
                        .main
                        .begin(row0_dm.clone())
                        .fetch::<m![Hidden % 32 / 8], m![Hidden % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Hidden % 32 / 8], m![Hidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0x7fff_ffff))
                        .vector_narrow_split::<m![Hidden % 32 / 4], m![Hidden % 4]>()
                        .vector_intra_slice_reduce::<Hidden, m![1], m![1 # 4]>(
                            IntraSliceReduceOpF32::Max,
                        )
                        .vector_fp_div(448.0_f32)
                        .vector_widen_pad::<m![1 # 8]>()
                        .vector_clip(ClipBinaryOpF32::Max, 1.0_f32 / (448.0 * 512.0))
                        .vector_inter_slice_reduce::<GuScaleCopySlices<Hidden, Intermediate>, m![1]>(
                            InterSliceReduceOpF32::Max,
                        )
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                    // SAFETY: Every `GuCopyParts` slice holds the identical row-0 scale.
                    let xs0_s: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![1 # 8],
                    > = unsafe { xs0_rep.view().reshape() };
                    let x0_fac: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![1 # 8],
                    > = device
                        .sub
                        .begin(xs0_s)
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    let x0_f8: DmTensor<
                        f8e4m3,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![1, Hidden % 32],
                    > = device
                        .main
                        .begin(row0_dm)
                        .fetch::<m![Hidden % 32 / 8], m![Hidden % 8]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Hidden % 32 / 8], m![Hidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![Hidden % 32 / 4], m![Hidden % 4]>()
                        .vector_fp_div(&x0_fac)
                        .vector_widen_concat::<m![Hidden % 32 / 8], m![Hidden % 8]>()
                        .vector_final()
                        .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                        .commit_trim::<m![Hidden % 8]>()
                        .commit();
                    let mut xs0_kept: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![1 # 8],
                    > = DmTensor::new();
                    xs0_rep
                        .view()
                        .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
                        ]>(0)
                        .to_dm_view(&mut device.tdma, xs0_kept.view_mut());
                    let gs_k_raw: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![TopK / 2, Term, Intermediate % 16],
                    > = gu_scales_all
                        .view()
                        .gather::<m![Experts], m![Intermediate / 16, Term, Intermediate % 16]>()
                        .by_byte_offsets::<m![ClusterHalf, TopK / 2]>(&gs_offs)
                        .to_dm(&mut device.tdma);
                    // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                    let gs_k_dm: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![TopK / 2, Term, Intermediate % 16],
                    > = unsafe { gs_k_raw.view().reshape() };
                    let down_k: DmTensor<
                        f8e4m3,
                        Chips,
                        PairCl,
                        DownSlices<Hidden, Intermediate>,
                        m![
                            TopK / 2,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ],
                    > = down_codes_all
                        .view()
                        .gather::<m![Experts], m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate / 16,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>()
                        .by_byte_offsets::<m![ClusterHalf, TopK / 2]>(&down_offs)
                        .to_dm(&mut device.tdma);
                    let ds_k: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            TopK / 2,
                            1 # ({ Di16<Intermediate> } / (TopK / 2))
                        ],
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = down_scales_all
                        .view()
                        .gather::<m![Experts], m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>()
                        .by_byte_offsets::<m![ClusterHalf, TopK / 2]>(&ds_offs)
                        .to_dm(&mut device.tdma);

                    let mut x0_f8_pad: DmTensor<
                        f8e4m3,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Live1Lane, Hidden % 32],
                    > = DmTensor::new();
                    x0_f8.view().to_dm_view(
                        &mut device.tdma,
                        x0_f8_pad
                            .view_mut()
                            .tile::<m![Live1Lane], 1, m![Live1Lane = 1 #{!} 8, Hidden % 32]>(0),
                    );
                    let x0_trf: TrfTensor<
                        f8e4m3,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Live1Lane],
                        m![Hidden % 32],
                    > = device
                        .sub
                        .begin(x0_f8_pad.view())
                        .fetch::<m![Live1Lane], m![Hidden % 32]>()
                        .collect::<m![Live1Lane], m![Hidden % 32]>()
                        .to_trf();
                    let gs_k_vrf: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![TopK / 2, Term, Intermediate % 16 / 8, Intermediate % 8],
                    > = device
                        .sub
                        .begin(gs_k_dm)
                        .fetch::<m![TopK / 2, Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .collect::<m![TopK / 2, Term, Intermediate % 16 / 8], m![Intermediate % 8]>(
                        )
                        .to_vrf();
                    let xs0_vrf: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![1 # 8],
                    > = device
                        .sub
                        .begin(xs0_kept.view())
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .to_vrf();
                    let gu_k_out: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![TopK / 2, Term, Intermediate % 16 / 8, Intermediate % 8, Live1Lane],
                    > = device
                        .main
                        .begin(gu_k.view())
                        .fetch::<m![
                            TopK / 2,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8 / 4
                        ], m![Intermediate % 4, Hidden % 8]>()
                        .collect::<m![
                            (
                                TopK / 2,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8
                            ),
                            Intermediate % 8 / 4
                        ], m![Intermediate % 4, Hidden % 8]>()
                        .contract_outer::<m![
                            TopK / 2,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8
                        ], m![Intermediate % 8, Hidden % 8], _, _, _>(&x0_trf)
                        .contract_packet::<m![Intermediate % 8]>()
                        .contract_time::<m![
                            TopK / 2,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8
                        ]>()
                        .contract_lane::<m![
                            TopK / 2,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Intermediate % 8
                        ], m![Live1Lane]>(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<
                            GuKept<Hidden, Intermediate>,
                            m![TopK / 2, Term, Intermediate % 16 / 8, Intermediate % 8],
                        >(InterSliceReduceOpF32::Add)
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            TopK / 2,
                            Term,
                            Intermediate % 16 / 8,
                            Intermediate % 8,
                            Live1Lane / 4
                        ], m![Live1Lane % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &gs_k_vrf)
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &xs0_vrf)
                        .vector_widen_concat::<m![
                            TopK / 2,
                            Term,
                            Intermediate % 16 / 8,
                            Intermediate % 8
                        ], m![Live1Lane]>()
                        .vector_final()
                        .commit_trim::<m![Live1Lane]>()
                        .commit();
                    let up_k_vrf: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![TopK / 2, Intermediate % 16 / 8, Intermediate % 8, Live1Lane],
                    > = device
                        .sub
                        .begin(gu_k_out.view().tile::<m![Term], 1, m![
                            TopK / 2,
                            Term = 1 # 2,
                            Intermediate % 16 / 8,
                            Intermediate % 8,
                            Live1Lane
                        ]>(1))
                        .fetch::<m![TopK / 2, Intermediate % 16 / 8, Intermediate % 8], m![Live1Lane]>(
                        )
                        .collect::<m![TopK / 2, Intermediate % 16 / 8, Intermediate % 8], m![
                            Live1Lane
                        ]>()
                        .to_vrf();
                    let mid_k_sums = device
                        .main
                        .begin(gu_k_out.view().tile::<m![Term], 1, m![
                            TopK / 2,
                            Term = 1 # 2,
                            Intermediate % 16 / 8,
                            Intermediate % 8,
                            Live1Lane
                        ]>(0))
                        .fetch::<m![TopK / 2, Intermediate % 16 / 8, Intermediate % 8], m![Live1Lane]>(
                        )
                        .collect::<m![TopK / 2, Intermediate % 16 / 8, Intermediate % 8], m![
                            Live1Lane
                        ]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            TopK / 2,
                            Intermediate % 16 / 8,
                            Intermediate % 8,
                            Live1Lane / 4
                        ], m![Live1Lane % 4]>()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_k_vrf)
                        .vector_widen_concat::<m![
                            TopK / 2,
                            Intermediate % 16 / 8,
                            Intermediate % 8
                        ], m![Live1Lane]>()
                        .vector_final();
                    let mut mid_k: DmTensor<
                        bf16,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![TopK / 2, Live1Lane, Intermediate % 16],
                    > = DmTensor::new();
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![Live1Lane],
                        m![
                            TopK / 2,
                            Intermediate % 16 / 8,
                            Intermediate % 8 / 4,
                            Live1Lane
                        ],
                        m![Intermediate % 4],
                        _,
                        _,
                    >(mid_k_sums, mid_k.view_mut());
                    let mid_k_trf: TrfTensor<
                        bf16,
                        Chips,
                        PairCl,
                        DownSlices<Hidden, Intermediate>,
                        m![Live1Lane],
                        m![TopK / 2, Intermediate % 16],
                    > = {
                        // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
                        let mid_cl: DmTensorView<
                            '_,
                            bf16,
                            Chips,
                            PairCl,
                            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                            m![TopK / 2, Live1Lane, Intermediate % 16],
                        > = unsafe { mid_k.view().reshape() };
                        let mut raw: DmTensor<
                            bf16,
                            Chips,
                            PairCl,
                            m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
                            m![TopK / 2, Live1Lane, Intermediate % 16],
                        > = DmTensor::new();
                        mid_cl.to_dm_view(&mut device.tdma, raw.view_mut());
                        // SAFETY: `256 / Di16 == DownHParts == H / Dhb`, matching `DownSlices`.
                        let mid_local: DmTensor<
                            bf16,
                            Chips,
                            PairCl,
                            DownSlices<Hidden, Intermediate>,
                            m![TopK / 2, Live1Lane, Intermediate % 16],
                        > = unsafe { raw.reshape() };
                        device
                            .sub
                            .begin(mid_local.view())
                            .fetch::<m![Live1Lane, TopK / 2], m![Intermediate % 16]>()
                            .collect::<m![Live1Lane, TopK / 2], m![Intermediate % 16]>()
                            .to_trf()
                    };
                    let ds_k_vrf: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            TopK / 2,
                            1 # ({ Di16<Intermediate> } / (TopK / 2))
                        ],
                        m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                    > = device
                        .sub
                        .begin(ds_k.view())
                        .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                        .to_vrf();
                    let down_k_sums = device
                        .main
                        .begin(down_k.view())
                        .fetch::<m![
                            TopK / 2,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .fetch_table_lookup::<bf16>()
                        .collect::<m![
                            (
                                TopK / 2,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4
                            ),
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .contract_outer::<m![
                            TopK / 2,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4
                        ], m![Hidden % 8, Intermediate % 4], _, _, _>(
                            &mid_k_trf
                        )
                        .contract_packet::<m![Hidden % 8]>()
                        .contract_time::<m![
                            TopK / 2,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8
                        ]>()
                        .contract_lane::<m![
                            TopK / 2,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Hidden % 8
                        ], m![Live1Lane]>(LaneMode::Interleaved)
                        .vector_init()
                        .vector_inter_slice_reduce::<m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            TopK / 2,
                            1 # ({ Di16<Intermediate> } / (TopK / 2))
                        ], m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8]>(
                            InterSliceReduceOpF32::Add,
                        )
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Hidden % 8,
                            Live1Lane / 4
                        ], m![Live1Lane % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &ds_k_vrf)
                        .vector_widen_concat::<m![
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Hidden % 8
                        ], m![Live1Lane]>()
                        .vector_final();
                    let mut down_k_out: DmTensor<
                        bf16,
                        Chips,
                        PairCl,
                        m![
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            TopK / 2,
                            1 # ({ Di16<Intermediate> } / (TopK / 2))
                        ],
                        m![Live1Lane, Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = DmTensor::new();
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![Live1Lane],
                        m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 4, Live1Lane],
                        m![Hidden % 4],
                        _,
                        _,
                    >(down_k_sums, down_k_out.view_mut());
                    // SAFETY: Slot rows `0..TopK` are contiguous at the start of `slot_out`.
                    let slots_row0 = unsafe {
                        slot_out
                            .view_mut()
                            .reshape::<Chips, m![{ Pb<Rows> }, { Cb<Rows> }, ClusterHalf, TopK / 2, Hidden]>()
                    };
                    down_k_out
                        .view()
                        .tile::<m![Live1Lane], 1, m![Live1Lane = 1 # 8, Hidden % ({ Dhb<Hidden, Intermediate> })]>(
                            0,
                        )
                        .to_hbm_view(
                            &mut device.tdma,
                            slots_row0
                                .tile::<m![{ Pb<Rows> }], 1, m![
                                    { Pb<Rows> } = 1 #{!} ({ Pb<Rows> }),
                                    { Cb<Rows> },
                                    ClusterHalf,
                                    TopK / 2,
                                    Hidden
                                ]>(0)
                                .tile::<m![{ Cb<Rows> }], 1, m![
                                    { Pb<Rows> } = 1 #{!} ({ Pb<Rows> }),
                                    { Cb<Rows> } = 1 #{!} ({ Cb<Rows> }),
                                    ClusterHalf,
                                    TopK / 2,
                                    Hidden
                                ]>(0),
                        );
                } else {
                    type GuQuantOne<H, I, W> = Quantization<
                        m![W, H % 32 / 8],
                        m![W, H % 32 / 4],
                        H,
                        m![W],
                        GuScaleCopySlices<H, I>,
                        m![1],
                        m![W],
                    >;

                    let row0_dm: DmTensor<
                        bf16,
                        Chips,
                        PairCl,
                        m![256 / (Hidden / 32), Hidden / 32],
                        m![1, Hidden % 32],
                    > = x
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, Hidden]>(0)
                        .to_dm(&mut device.tdma);
                    let mut x_p: BatchXDm<Hidden, Wave, Chips, PairCl> = DmTensor::new();
                    x_p.view_mut()
                        .memset(const { bf16::from_f32(0.0) }, &mut device.sub);
                    row0_dm.view().to_dm_view(
                        &mut device.tdma,
                        x_p.view_mut()
                            .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, Hidden % 32]>(0),
                    );
                    // SAFETY: Each `I / Gb` block replica holds identical row-0 activations.
                    let bx_p: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave, Hidden % 32],
                    > = unsafe { x_p.view().reshape() };
                    let mut xs_rep: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuScaleCopySlices<Hidden, Intermediate>,
                        m![1, Wave / 2, Wave % 2],
                    > = DmTensor::new();
                    GuQuantOne::<Hidden, Intermediate, Wave>::scales_f32(
                        &mut device.main,
                        bx_p.clone(),
                    )
                    .commit_view(xs_rep.view_mut());
                    // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
                    let xs_s: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave],
                    > = unsafe { xs_rep.view().reshape() };
                    let x_fac: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave / 8, Wave % 8],
                    > = device
                        .sub
                        .begin(xs_s)
                        .fetch::<m![Wave / 8], m![Wave % 8]>()
                        .collect::<m![Wave / 8], m![Wave % 8]>()
                        .to_vrf();
                    let mut x_f8: BatchXF8Dm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();
                    GuQuantOne::<Hidden, Intermediate, Wave>::rows(&mut device.main, bx_p, &x_fac)
                        .commit_view(x_f8.view_mut());
                    // SAFETY: `(1, Wave / 2, Wave % 2) == Wave`.
                    let xs_flat: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuScaleCopySlices<Hidden, Intermediate>,
                        m![Wave],
                    > = unsafe { xs_rep.view().reshape() };
                    let mut xs_kept: XScaleKeptDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();
                    xs_flat
                        .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
                        ]>(0)
                        .to_dm_view(&mut device.tdma, xs_kept.view_mut());

                    let load_weights =
                        |device: &mut Device,
                         e: usize,
                         cl: usize,
                         gu_dst: &mut GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                         down_dst: &mut DownCodesDm<Hidden, Intermediate, Chips, PairCl>,
                         gs_dst: &mut DmTensor<
                            f32,
                            Chips,
                            PairCl,
                            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                            m![Term, Intermediate % 16],
                        >,
                         ds_dst: &mut DmTensor<
                            f32,
                            Chips,
                            PairCl,
                            DownOutSlices<Hidden, Intermediate, Wave>,
                            m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                        >| {
                            gu_codes_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    Intermediate / ({ Gb<Hidden, Intermediate> }),
                                    Hidden / 32,
                                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                    Term,
                                    Intermediate % 16 / 8,
                                    Hidden % 32 / 8,
                                    Intermediate % 8,
                                    Hidden % 8
                                ]>(e)
                                .to_dm_view(
                                    &mut device.tdma,
                                    gu_dst
                                        .view_mut()
                                        .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                                );
                            down_codes_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    Hidden / ({ Dhb<Hidden, Intermediate> }),
                                    Intermediate / 16,
                                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                    Intermediate % 16 / 4,
                                    Hidden % 8,
                                    Intermediate % 4
                                ]>(e)
                                .to_dm_view(
                                    &mut device.tdma,
                                    down_dst
                                        .view_mut()
                                        .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                                );
                            gu_scales_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    Intermediate / 16,
                                    Term,
                                    Intermediate % 16
                                ]>(e)
                                .to_dm_view(
                                    &mut device.tdma,
                                    gs_dst
                                        .view_mut()
                                        .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                                );
                            down_scales_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    Hidden / ({ Dhb<Hidden, Intermediate> }),
                                    Hidden % ({ Dhb<Hidden, Intermediate> })
                                ]>(e)
                                .to_dm_view(
                                    &mut device.tdma,
                                    ds_dst
                                        .view_mut()
                                        .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                                );
                        };

                    let run_row0_pair = |device: &mut Device,
                                         k0: usize,
                                         k1: Option<usize>,
                                         gu_p: &GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                                         down_p: &DownCodesDm<
                        Hidden,
                        Intermediate,
                        Chips,
                        PairCl,
                    >,
                                         gs_raw: &DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    >,
                                         ds_p: &DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    >,
                                         gu_out_p: &mut GuOutDm<
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        PairCl,
                    >,
                                         down_out_p: &mut DownOutDm<
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        PairCl,
                    >,
                                         slot_out: &mut HbmTensor<
                        bf16,
                        Chips,
                        m![{ Sc<Rows, TopK> }, Hidden],
                    >| {
                        // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)`.
                        let gs_dm: DmTensorView<
                            '_,
                            f32,
                            Chips,
                            PairCl,
                            GuKept<Hidden, Intermediate>,
                            m![Term, Intermediate % 16],
                        > = unsafe { gs_raw.view().reshape() };
                        let s_vrf: GuScaleVrf<Hidden, Intermediate, Chips, PairCl> = device
                            .sub
                            .begin(gs_dm)
                            .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .to_vrf();
                        let ds_vrf: DownScaleVrf<Hidden, Intermediate, Wave, Chips, PairCl> =
                            device
                                .sub
                                .begin(ds_p.view())
                                .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                                    Hidden % 8
                                ]>()
                                .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                                    Hidden % 8
                                ]>()
                                .to_vrf();
                        let x_trf = load_x_f8_trf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                            device,
                            x_f8.view(),
                        );
                        let a_vrf =
                            load_gu_act_scale_vrf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                                device,
                                xs_kept.view(),
                            );
                        contract_gu_main::<Hidden, Intermediate, Wave, Chips, PairCl, _>(
                            device,
                            gu_p.view(),
                            &x_trf,
                            &s_vrf,
                            &a_vrf,
                            gu_out_p.view_mut(),
                        );
                        let up_vrf: VrfTensor<
                            f32,
                            Chips,
                            PairCl,
                            GuKept<Hidden, Intermediate>,
                            m![Wave, Intermediate % 16 / 8, Intermediate % 8],
                        > = device
                            .sub
                            .begin(gu_out_p.view().tile::<m![Term], 1, m![
                                Term = 1 # 2,
                                Wave,
                                Intermediate % 16
                            ]>(1))
                            .fetch::<m![Wave], m![Intermediate % 16]>()
                            .fetch_cast::<f32>()
                            .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                            .to_vrf();
                        let mid_kept: MidDm<Hidden, Intermediate, Wave, Chips, PairCl> = device
                            .main
                            .begin(gu_out_p.view().tile::<m![Term], 1, m![
                                Term = 1 # 2,
                                Wave,
                                Intermediate % 16
                            ]>(0))
                            .fetch::<m![Wave], m![Intermediate % 16]>()
                            .fetch_cast::<f32>()
                            .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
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
                            .commit();
                        // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
                        let mid_cl: DmTensorView<
                            '_,
                            bf16,
                            Chips,
                            PairCl,
                            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                            m![Wave, Intermediate % 16],
                        > = unsafe { mid_kept.view().reshape() };
                        let mut mid_local_raw: DmTensor<
                            bf16,
                            Chips,
                            PairCl,
                            m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
                            m![Wave, Intermediate % 16],
                        > = DmTensor::new();
                        mid_cl.to_dm_view(&mut device.tdma, mid_local_raw.view_mut());
                        // SAFETY: `256 / Di16 == DownHParts`, matching `DownSlices`.
                        let mid_local: MidLocalDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                            unsafe { mid_local_raw.reshape() };
                        let mid_trf = load_mid_trf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                            device,
                            mid_local.view(),
                        );
                        contract_down_scaled_main::<Hidden, Intermediate, Wave, Chips, PairCl, _>(
                            device,
                            down_p.view(),
                            &mid_trf,
                            &ds_vrf,
                            down_out_p.view_mut(),
                        );
                        let store_lane0 = |device: &mut Device,
                                           cl: usize,
                                           k: usize,
                                           slot_out: &mut HbmTensor<
                            bf16,
                            Chips,
                            m![{ Sc<Rows, TopK> }, Hidden],
                        >| {
                            down_out_p
                                .view()
                                .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 # 2]>(cl)
                                .slice_tile::<m![Wave / 8], 1, m![
                                    Hidden / ({ Dhb<Hidden, Intermediate> }),
                                    Wave / 8 = 1 # (Wave / 8),
                                    1 # ({ Di<Intermediate, Wave> })
                                ]>(0)
                                .tile::<m![Wave % 8], 1, m![
                                    Wave % 8 = 1 # 8,
                                    Hidden % ({ Dhb<Hidden, Intermediate> })
                                ]>(0)
                                .to_hbm_view(
                                    &mut device.tdma,
                                    slot_out.view_mut().tile::<m![{ Sc<Rows, TopK> }], 1, m![
                                        { Sc<Rows, TopK> } = 1 #{!} ({ Sc<Rows, TopK> }),
                                        Hidden
                                    ]>(k),
                                );
                        };
                        store_lane0(device, 0, k0, slot_out);
                        if let Some(k_hi) = k1 {
                            store_lane0(device, 1, k_hi, slot_out);
                        }
                    };

                    let mut gu_a: GuCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                    let mut down_a: DownCodesDm<Hidden, Intermediate, Chips, PairCl> =
                        DmTensor::new();
                    let mut gs_a: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    > = DmTensor::new();
                    let mut ds_a: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = DmTensor::new();
                    let mut gu_b: GuCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                    let mut down_b: DownCodesDm<Hidden, Intermediate, Chips, PairCl> =
                        DmTensor::new();
                    let mut gs_b: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    > = DmTensor::new();
                    let mut ds_b: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = DmTensor::new();
                    let mut gu_out_p: GuOutDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();
                    let mut down_out_p: DownOutDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();

                    let idx_row0 = routes
                        .indices
                        .view()
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 1 # 2]>(0);
                    let read_e = |device: &mut Device, k: usize| -> usize {
                        idx_row0
                            .tile::<m![TopK], 1, m![Rows = 1 # Rows, TopK = 1 # TopK, 1 # 2]>(k)
                            .to_spm(&mut device.tdma) as usize
                    };

                    if const { TopK::SIZE == 8 } {
                        let e0 = read_e(device, 0);
                        let e1 = read_e(device, 1);
                        let e2 = read_e(device, 2);
                        let e3 = read_e(device, 3);
                        let e4 = read_e(device, 4);
                        let e5 = read_e(device, 5);
                        let e6 = read_e(device, 6);
                        let e7 = read_e(device, 7);
                        load_weights(device, e0, 0, &mut gu_a, &mut down_a, &mut gs_a, &mut ds_a);
                        load_weights(device, e1, 1, &mut gu_a, &mut down_a, &mut gs_a, &mut ds_a);
                        load_weights(device, e2, 0, &mut gu_b, &mut down_b, &mut gs_b, &mut ds_b);
                        load_weights(device, e3, 1, &mut gu_b, &mut down_b, &mut gs_b, &mut ds_b);
                        run_row0_pair(
                            device,
                            0,
                            Some(1),
                            &gu_a,
                            &down_a,
                            &gs_a,
                            &ds_a,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                        load_weights(device, e4, 0, &mut gu_a, &mut down_a, &mut gs_a, &mut ds_a);
                        load_weights(device, e5, 1, &mut gu_a, &mut down_a, &mut gs_a, &mut ds_a);
                        run_row0_pair(
                            device,
                            2,
                            Some(3),
                            &gu_b,
                            &down_b,
                            &gs_b,
                            &ds_b,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                        load_weights(device, e6, 0, &mut gu_b, &mut down_b, &mut gs_b, &mut ds_b);
                        load_weights(device, e7, 1, &mut gu_b, &mut down_b, &mut gs_b, &mut ds_b);
                        run_row0_pair(
                            device,
                            4,
                            Some(5),
                            &gu_a,
                            &down_a,
                            &gs_a,
                            &ds_a,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                        run_row0_pair(
                            device,
                            6,
                            Some(7),
                            &gu_b,
                            &down_b,
                            &gs_b,
                            &ds_b,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                    } else {
                        let pairs = TopK::SIZE / 2;
                        if pairs > 0 {
                            let e0 = read_e(device, 0);
                            let e1 = read_e(device, 1);
                            load_weights(
                                device,
                                e0,
                                0,
                                &mut gu_a,
                                &mut down_a,
                                &mut gs_a,
                                &mut ds_a,
                            );
                            load_weights(
                                device,
                                e1,
                                1,
                                &mut gu_a,
                                &mut down_a,
                                &mut gs_a,
                                &mut ds_a,
                            );
                            let half_iters = pairs.div_ceil(2);
                            for half in 0..half_iters {
                                let p_a = 2 * half;
                                let p_b = p_a + 1;
                                if p_b < pairs {
                                    let nb0 = read_e(device, 2 * p_b);
                                    let nb1 = read_e(device, 2 * p_b + 1);
                                    load_weights(
                                        device,
                                        nb0,
                                        0,
                                        &mut gu_b,
                                        &mut down_b,
                                        &mut gs_b,
                                        &mut ds_b,
                                    );
                                    load_weights(
                                        device,
                                        nb1,
                                        1,
                                        &mut gu_b,
                                        &mut down_b,
                                        &mut gs_b,
                                        &mut ds_b,
                                    );
                                }
                                run_row0_pair(
                                    device,
                                    2 * p_a,
                                    Some(2 * p_a + 1),
                                    &gu_a,
                                    &down_a,
                                    &gs_a,
                                    &ds_a,
                                    &mut gu_out_p,
                                    &mut down_out_p,
                                    &mut slot_out,
                                );
                                let p_a_next = p_a + 2;
                                if p_a_next < pairs {
                                    let na0 = read_e(device, 2 * p_a_next);
                                    let na1 = read_e(device, 2 * p_a_next + 1);
                                    load_weights(
                                        device,
                                        na0,
                                        0,
                                        &mut gu_a,
                                        &mut down_a,
                                        &mut gs_a,
                                        &mut ds_a,
                                    );
                                    load_weights(
                                        device,
                                        na1,
                                        1,
                                        &mut gu_a,
                                        &mut down_a,
                                        &mut gs_a,
                                        &mut ds_a,
                                    );
                                }
                                if p_b < pairs {
                                    run_row0_pair(
                                        device,
                                        2 * p_b,
                                        Some(2 * p_b + 1),
                                        &gu_b,
                                        &down_b,
                                        &gs_b,
                                        &ds_b,
                                        &mut gu_out_p,
                                        &mut down_out_p,
                                        &mut slot_out,
                                    );
                                }
                            }
                        }
                        if const { TopK::SIZE % 2 == 1 } {
                            let k_last = TopK::SIZE - 1;
                            let e_last = read_e(device, k_last);
                            load_weights(
                                device,
                                e_last,
                                0,
                                &mut gu_a,
                                &mut down_a,
                                &mut gs_a,
                                &mut ds_a,
                            );
                            load_weights(
                                device,
                                e_last,
                                1,
                                &mut gu_a,
                                &mut down_a,
                                &mut gs_a,
                                &mut ds_a,
                            );
                            run_row0_pair(
                                device,
                                k_last,
                                None,
                                &gu_a,
                                &down_a,
                                &gs_a,
                                &ds_a,
                                &mut gu_out_p,
                                &mut down_out_p,
                                &mut slot_out,
                            );
                        }
                    }
                }
            }
        }
    }
    if run_general {
        let mut src_row_dm: ExpertPacked<i32, Experts, Rows, Chips> = DmTensor::new();
        let mut scatter_dm: ExpertPacked<i32, Experts, Rows, Chips> = DmTensor::new();
        let mut waves_pair: ExpertPair<i32, Experts, Chips> = DmTensor::new();
        let mut gather_w0: HbmTensor<i32, Chips, m![Experts, Wave]> = HbmTensor::new();
        let mut scatter_w0: HbmTensor<i32, Chips, m![Experts, Wave]> = HbmTensor::new();
        let mut max_waves_hbm: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        let mut num_active_hbm: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        let mut num_overflow_hbm: HbmTensor<i32, Chips, m![1]> = HbmTensor::new();
        let mut group_mask: Option<
            DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Symbol<GroupCount<Experts>> }, 1 # 2]>,
        > = if const {
            !((Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE) <= i32::MAX as usize
                && Experts::SIZE > PairGroup::SIZE)
                && Experts::SIZE / PairGroup::SIZE > 1
        } {
            Some(DmTensor::new())
        } else {
            None
        };

        #[allow(clippy::too_many_arguments)]
        fn compact_prefix_into<
            CompRows: AxisName,
            Rows: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Experts: AxisName,
            TopK: AxisName,
            Wave: AxisName,
            Chips: M,
        >(
            device: &mut Device,
            indices: &HbmTensor<i32, Chips, m![Rows, TopK, 1 # 2]>,
            local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
            row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
            live_rows: Option<&Value<Chips>>,
            src_dst: &mut ExpertPacked<i32, Experts, Rows, Chips>,
            scat_dst: &mut ExpertPacked<i32, Experts, Rows, Chips>,
            waves_dst: &mut ExpertPair<i32, Experts, Chips>,
            gather_w0_dst: &mut HbmTensor<i32, Chips, m![Experts, Wave]>,
            scatter_w0_dst: &mut HbmTensor<i32, Chips, m![Experts, Wave]>,
            max_w_dst: &mut HbmTensor<i32, Chips, m![1]>,
            num_act_dst: &mut HbmTensor<i32, Chips, m![1]>,
            num_ovf_dst: &mut HbmTensor<i32, Chips, m![1]>,
            group_mask: &mut Option<
                DmTensor<
                    i32,
                    Chips,
                    Cluster,
                    m![1 # 256],
                    m![{ Symbol<GroupCount<Experts>> }, 1 # 2],
                >,
            >,
        ) -> (usize, usize, bool, usize, bool) {
            // SAFETY: First `CompRows` rows hold all live rows; last `CompRows` block of `row_ranks` holds `[(CompRows-1-r)<<8]`.
            let idx_sub: HbmTensor<i32, Chips, m![CompRows, TopK, 1 # 2]> = unsafe {
                indices
                    .view()
                    .reshape::<Chips, m![Rows / CompRows, CompRows, TopK, 1 # 2]>()
                    .tile::<m![Rows / CompRows], 1, m![
                        Rows / CompRows = 1 # (Rows / CompRows),
                        CompRows,
                        TopK,
                        1 # 2
                    ]>(0)
                    .alias()
            };
            // SAFETY: Trailing `CompRows` slice carries `[(CompRows-1-r)<<8]` ranks.
            let ranks_sub: HbmTensor<i32, Chips, m![CompRows, 1 # 2]> = unsafe {
                row_ranks
                    .view()
                    .reshape::<Chips, m![Rows / CompRows, CompRows, 1 # 2]>()
                    .tile::<m![Rows / CompRows], 1, m![
                        Rows / CompRows = 1 # (Rows / CompRows),
                        CompRows,
                        1 # 2
                    ]>(Rows::SIZE / CompRows::SIZE - 1)
                    .alias()
            };
            let (keys, ranks_dm) = build_keys_packed::<CompRows, Experts, TopK, Chips>(
                device, &idx_sub, local_ids, &ranks_sub, live_rows,
            );
            let (excl, w) = compute_prefix_waves::<CompRows, Experts, Wave, Chips>(device, &keys);
            let (mw_h, na_h, no_h) = wave_stats::<Experts, Chips>(device, &w);
            let mw_val = mw_h.view().to_spm(&mut device.tdma) as usize;
            let na_val = na_h.view().to_spm(&mut device.tdma) as usize;
            w.view().to_dm_view(&mut device.tdma, waves_dst.view_mut());
            mw_h.view()
                .to_hbm_view(&mut device.tdma, max_w_dst.view_mut());
            na_h.view()
                .to_hbm_view(&mut device.tdma, num_act_dst.view_mut());
            no_h.view()
                .to_hbm_view(&mut device.tdma, num_ovf_dst.view_mut());

            let active_supergroup_threshold: usize =
                const { if Rows::SIZE <= 64 { 54 } else { 48 } };
            let mut active_groups: usize = 0;
            let mut has_group_mask = false;
            let run_sg = if const {
                (Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE) <= i32::MAX as usize
                    && Experts::SIZE > PairGroup::SIZE
            } {
                if mw_val > 1 {
                    na_val >= active_supergroup_threshold
                } else {
                    na_val > 0
                }
            } else if const { Experts::SIZE / PairGroup::SIZE > 1 } {
                if na_val >= active_supergroup_threshold {
                    true
                } else if na_val > 0 {
                    if let Some(mask) = group_mask.as_mut() {
                        let waves_all = gather_waves_all::<Experts, Chips>(device, &w);
                        active_groups =
                            active_group_mask_into::<Experts, Chips>(device, &waves_all, mask);
                        has_group_mask = true;
                    }
                    let min_active = if const { Rows::SIZE <= 64 } {
                        2 * active_groups + 2
                    } else {
                        active_groups + 2
                    };
                    active_groups > 0 && na_val >= min_active
                } else {
                    false
                }
            } else {
                na_val >= active_supergroup_threshold
            };

            let mut handled_w0: usize = 0;
            if const {
                Wave::SIZE <= 16 && Experts::SIZE == 256 && Experts::SIZE.is_multiple_of(Wave::SIZE)
            } {
                if mw_val == 1 && run_sg {
                    extract_wave0_hbm::<CompRows, Rows, Hidden, Experts, TopK, Wave, Chips>(
                        device,
                        &keys,
                        &excl,
                        local_ids,
                        gather_w0_dst,
                        scatter_w0_dst,
                    );
                    handled_w0 = 1;
                }
            }
            if handled_w0 == 0 && na_val > 0 {
                let (s, c) =
                    finish_butterfly_waves::<CompRows, Rows, Hidden, Experts, TopK, Wave, Chips>(
                        device, &keys, &ranks_dm, &excl,
                    );
                // SAFETY: `Rows / CompRows` prefix tile matches `CompRows` packed vectors.
                unsafe {
                    s.view().to_dm_view(
                        &mut device.tdma,
                        src_dst
                            .view_mut()
                            .reshape::<Chips, CompactCl, CompactSl<Experts>, m![
                                Rows / CompRows,
                                CompRows / 8,
                                CompRows % 8
                            ]>()
                            .tile::<m![Rows / CompRows], 1, m![
                                Rows / CompRows = 1 #{!} (Rows / CompRows),
                                CompRows / 8,
                                CompRows % 8
                            ]>(0),
                    );
                    c.view().to_dm_view(
                        &mut device.tdma,
                        scat_dst
                            .view_mut()
                            .reshape::<Chips, CompactCl, CompactSl<Experts>, m![
                                Rows / CompRows,
                                CompRows / 8,
                                CompRows % 8
                            ]>()
                            .tile::<m![Rows / CompRows], 1, m![
                                Rows / CompRows = 1 #{!} (Rows / CompRows),
                                CompRows / 8,
                                CompRows % 8
                            ]>(0),
                    );
                }
                if run_sg {
                    // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                    let src_row_w0_view = unsafe {
                        src_dst
                            .view()
                            .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
                    }
                    .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                        { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                        Wave
                    ]>(0);
                    device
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
                        .view()
                        .to_hbm_view(&mut device.tdma, gather_w0_dst.view_mut());
                    // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                    let scatter_w0_view = unsafe {
                        scat_dst
                            .view()
                            .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
                    }
                    .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                        { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                        Wave
                    ]>(0);
                    device
                        .main
                        .begin(scatter_w0_view)
                        .fetch::<m![Wave / 8], m![Wave % 8]>()
                        .collect::<m![Wave / 8], m![Wave % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_final()
                        .commit_trim::<m![Wave % 8]>()
                        .commit::<m![Wave]>()
                        .view()
                        .to_hbm_view(&mut device.tdma, scatter_w0_dst.view_mut());
                }
            }
            (mw_val, na_val, run_sg, active_groups, has_group_mask)
        }

        let (max_waves_val, num_active_val, run_supergroup, active_groups, has_group_mask) = if const {
            (Rows::SIZE == 32 || Rows::SIZE == 64) && Wave::SIZE <= 16
        } {
            if let Some(lv) = live_rows_val {
                if lv <= 16 {
                    compact_prefix_into::<
                        ConstLen<16>,
                        Rows,
                        Hidden,
                        Intermediate,
                        Experts,
                        TopK,
                        Wave,
                        Chips,
                    >(
                        device,
                        &routes.indices,
                        local_ids,
                        row_ranks,
                        live_rows,
                        &mut src_row_dm,
                        &mut scatter_dm,
                        &mut waves_pair,
                        &mut gather_w0,
                        &mut scatter_w0,
                        &mut max_waves_hbm,
                        &mut num_active_hbm,
                        &mut num_overflow_hbm,
                        &mut group_mask,
                    )
                } else {
                    compact_prefix_into::<
                        Rows,
                        Rows,
                        Hidden,
                        Intermediate,
                        Experts,
                        TopK,
                        Wave,
                        Chips,
                    >(
                        device,
                        &routes.indices,
                        local_ids,
                        row_ranks,
                        live_rows,
                        &mut src_row_dm,
                        &mut scatter_dm,
                        &mut waves_pair,
                        &mut gather_w0,
                        &mut scatter_w0,
                        &mut max_waves_hbm,
                        &mut num_active_hbm,
                        &mut num_overflow_hbm,
                        &mut group_mask,
                    )
                }
            } else {
                compact_prefix_into::<Rows, Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>(
                    device,
                    &routes.indices,
                    local_ids,
                    row_ranks,
                    live_rows,
                    &mut src_row_dm,
                    &mut scatter_dm,
                    &mut waves_pair,
                    &mut gather_w0,
                    &mut scatter_w0,
                    &mut max_waves_hbm,
                    &mut num_active_hbm,
                    &mut num_overflow_hbm,
                    &mut group_mask,
                )
            }
        } else if const { Rows::SIZE == 256 && Wave::SIZE <= 16 } {
            if let Some(lv) = live_rows_val {
                if lv <= 128 {
                    compact_prefix_into::<
                        Half<Rows>,
                        Rows,
                        Hidden,
                        Intermediate,
                        Experts,
                        TopK,
                        Wave,
                        Chips,
                    >(
                        device,
                        &routes.indices,
                        local_ids,
                        row_ranks,
                        live_rows,
                        &mut src_row_dm,
                        &mut scatter_dm,
                        &mut waves_pair,
                        &mut gather_w0,
                        &mut scatter_w0,
                        &mut max_waves_hbm,
                        &mut num_active_hbm,
                        &mut num_overflow_hbm,
                        &mut group_mask,
                    )
                } else {
                    compact_prefix_into::<
                        Rows,
                        Rows,
                        Hidden,
                        Intermediate,
                        Experts,
                        TopK,
                        Wave,
                        Chips,
                    >(
                        device,
                        &routes.indices,
                        local_ids,
                        row_ranks,
                        live_rows,
                        &mut src_row_dm,
                        &mut scatter_dm,
                        &mut waves_pair,
                        &mut gather_w0,
                        &mut scatter_w0,
                        &mut max_waves_hbm,
                        &mut num_active_hbm,
                        &mut num_overflow_hbm,
                        &mut group_mask,
                    )
                }
            } else {
                compact_prefix_into::<Rows, Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>(
                    device,
                    &routes.indices,
                    local_ids,
                    row_ranks,
                    live_rows,
                    &mut src_row_dm,
                    &mut scatter_dm,
                    &mut waves_pair,
                    &mut gather_w0,
                    &mut scatter_w0,
                    &mut max_waves_hbm,
                    &mut num_active_hbm,
                    &mut num_overflow_hbm,
                    &mut group_mask,
                )
            }
        } else {
            compact_prefix_into::<Rows, Rows, Hidden, Intermediate, Experts, TopK, Wave, Chips>(
                device,
                &routes.indices,
                local_ids,
                row_ranks,
                live_rows,
                &mut src_row_dm,
                &mut scatter_dm,
                &mut waves_pair,
                &mut gather_w0,
                &mut scatter_w0,
                &mut max_waves_hbm,
                &mut num_active_hbm,
                &mut num_overflow_hbm,
                &mut group_mask,
            )
        };

        if run_supergroup {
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

            // SAFETY: `Experts == (Experts / PairGroup, Experts % PairGroup / SuperGroup, Experts % SuperGroup)`.
            let gu_codes_grp = unsafe {
                gu_codes_all.view().reshape::<Chips, m![
                    Experts / PairGroup,
                    Experts % PairGroup / SuperGroup,
                    Experts % SuperGroup,
                    Intermediate / ({ Gb<Hidden, Intermediate> }),
                    Hidden / 32,
                    Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                    Term,
                    Intermediate % 16 / 8,
                    Hidden % 32 / 8,
                    Intermediate % 8,
                    Hidden % 8
                ]>()
            };
            // SAFETY: `Experts == (Experts / PairGroup, Experts % PairGroup / SuperGroup, Experts % SuperGroup)`.
            let down_codes_grp = unsafe {
                down_codes_all.view().reshape::<Chips, m![
                    Experts / PairGroup,
                    Experts % PairGroup / SuperGroup,
                    Experts % SuperGroup,
                    Hidden / ({ Dhb<Hidden, Intermediate> }),
                    Intermediate / 16,
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % 16 / 4,
                    Hidden % 8,
                    Intermediate % 4
                ]>()
            };

            let load_gu_grp = |device: &mut Device,
                               grp: usize,
                               dst: &mut GuCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >| {
                gu_codes_grp
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                        Hidden / 32,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(grp)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let load_down_grp = |device: &mut Device,
                                 grp: usize,
                                 dst: &mut DownCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            >| {
                down_codes_grp
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate / 16,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % 16 / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(grp)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let alias_grp_offs = |tbl: &HbmTensorView<
                '_,
                i32,
                Chips,
                m![
                    Experts / PairGroup,
                    Experts % PairGroup / SuperGroup,
                    Experts % SuperGroup,
                    Wave
                ],
            >,
                                  grp: usize|
             -> HbmTensor<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            > {
                // SAFETY: `Experts / PairGroup` is outermost, so each group tile is contiguous and read-only.
                unsafe {
                    tbl.tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Wave
                    ]>(grp)
                        .alias()
                }
            };

            let gather_grp = |device: &mut Device,
                              g_offs: &HbmTensor<
                i32,
                Chips,
                m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >,
                              dst: &mut GatherXGrpDm<
                Experts,
                Hidden,
                Wave,
                Chips,
                ExpCluster<Experts>,
            >| {
                x.view()
                    .gather::<m![Rows], m![Hidden]>()
                    .by_byte_offsets::<m![
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Wave
                    ]>(g_offs)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let scatter_grp =
                |device: &mut Device,
                 slot_out: &mut HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
                 s_offs: &HbmTensor<
                    i32,
                    Chips,
                    m![Experts % PairGroup / SuperGroup, Experts % SuperGroup, Wave],
                >,
                 down_dm: DownOutGrpDm<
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
                        .from_dm(&mut device.tdma, down_dm);
                };

            let run_gu_grp = |device: &mut Device,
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
            >|
             -> GuOutRawGrpDm<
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
                    m![Experts % SuperGroup, Wave / 8, Hidden % 32],
                > = device
                    .sub
                    .begin(batch_x_f8.view())
                    .fetch::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Hidden % 32]>()
                    .collect::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Hidden % 32]>()
                    .to_trf();
                device
                    .main
                    .begin(gu_codes.view())
                    .fetch::<m![
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8,
                        Intermediate % 8 / 4
                    ], m![Intermediate % 4, Hidden % 8]>()
                    .collect::<m![
                        (
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8
                        ),
                        Intermediate % 8 / 4
                    ], m![Intermediate % 4, Hidden % 8]>()
                    .contract_outer::<m![
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8,
                        Wave / 8
                    ], m![Intermediate % 8, Hidden % 8], _, _, _>(&x_trf)
                    .contract_packet::<m![Intermediate % 8]>()
                    .contract_time::<m![
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Wave / 8
                    ]>()
                    .contract_lane::<m![
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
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
                    .vector_final()
                    .commit_trim::<m![Wave % 8]>()
                    .commit()
            };

            let run_swiglu_scaled_grp = |device: &mut Device,
                                         gu_out: &GuOutRawGrpDm<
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
                                         s_grp: DmTensorView<
                '_,
                f32,
                Chips,
                ExpCluster<Experts>,
                GuKept<Hidden, Intermediate>,
                m![Experts % SuperGroup, Term, Intermediate % 16],
            >|
             -> MidGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > {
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
                let s_vrf: VrfTensor<
                        f32,
                        Chips,
                        ExpCluster<Experts>,
                        GuKept<Hidden, Intermediate>,
                        m![Experts % SuperGroup, Term, Intermediate % 16 / 8, Intermediate % 8],
                    > = device
                        .sub
                        .begin(s_grp)
                        .fetch::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .collect::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .to_vrf();
                let scaled: GuOutRawGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                > = device
                    .main
                    .begin(gu_out.view())
                    .fetch::<m![
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16 / 8,
                        Wave / 8,
                        Intermediate % 8
                    ], m![Wave % 8]>()
                    .collect::<m![
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16 / 8,
                        Wave / 8,
                        Intermediate % 8
                    ], m![Wave % 8]>()
                    .vector_init()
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
                let mut out: MidGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                > = DmTensor::new();
                if const { SuperGroup::SIZE * Wave::SIZE * 16 * 4 <= 4096 } {
                    #[derive(Clone, Debug)]
                    struct SwiGluVrfWave<W>(PhantomData<W>);
                    impl<W: AxisName> AxisName for SwiGluVrfWave<W> {
                        const NAME: Ident = Ident::new("SwiGluVrfWave");
                        const SIZE: usize = if W::SIZE <= 8 { W::SIZE } else { 8 };
                    }
                    type Vw<W> = Symbol<SwiGluVrfWave<W>>;
                    let scaled_vw = unsafe {
                        scaled
                            .view()
                            .reshape::<Chips, ExpCluster<Experts>, GuKept<Hidden, Intermediate>, m![
                                Experts % SuperGroup,
                                Term,
                                Intermediate % 16 / 8,
                                Wave / ({ Vw<Wave> }),
                                { Vw<Wave> } / 8,
                                Intermediate % 8,
                                { Vw<Wave> } % 8
                            ]>()
                    }
                    .tile::<m![Wave / ({ Vw<Wave> })], 1, m![
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16 / 8,
                        Wave / ({ Vw<Wave> }) = 1 # (Wave / ({ Vw<Wave> })),
                        { Vw<Wave> } / 8,
                        Intermediate % 8,
                        { Vw<Wave> } % 8
                    ]>(0);
                    let up_vrf: VrfTensor<
                        f32,
                        Chips,
                        ExpCluster<Experts>,
                        GuKept<Hidden, Intermediate>,
                        m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8,
                            { Vw<Wave> } % 8
                        ],
                    > = device
                        .sub
                        .begin(scaled_vw.clone().tile::<m![Term], 1, m![
                            Experts % SuperGroup,
                            Term = 1 # 2,
                            Intermediate % 16 / 8,
                            Wave / ({ Vw<Wave> }) = 1 # (Wave / ({ Vw<Wave> })),
                            { Vw<Wave> } / 8,
                            Intermediate % 8,
                            { Vw<Wave> } % 8
                        ]>(1))
                        .fetch::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8
                        ], m![{ Vw<Wave> } % 8]>()
                        .collect::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8
                        ], m![{ Vw<Wave> } % 8]>()
                        .to_vrf();
                    let mid_sums = device
                        .main
                        .begin(scaled_vw.tile::<m![Term], 1, m![
                            Experts % SuperGroup,
                            Term = 1 # 2,
                            Intermediate % 16 / 8,
                            Wave / ({ Vw<Wave> }) = 1 # (Wave / ({ Vw<Wave> })),
                            { Vw<Wave> } / 8,
                            Intermediate % 8,
                            { Vw<Wave> } % 8
                        ]>(0))
                        .fetch::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8
                        ], m![{ Vw<Wave> } % 8]>()
                        .collect::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8
                        ], m![{ Vw<Wave> } % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8,
                            { Vw<Wave> } % 8 / 4
                        ], m![{ Vw<Wave> } % 4]>()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8
                        ], m![{ Vw<Wave> } % 8]>()
                        .vector_final();
                    let out_vw = unsafe {
                        out.view_mut()
                            .reshape::<Chips, ExpCluster<Experts>, GuKept<Hidden, Intermediate>, m![
                                Experts % SuperGroup,
                                Wave / ({ Vw<Wave> }),
                                { Vw<Wave> },
                                Intermediate % 16
                            ]>()
                    }
                    .tile::<m![Wave / ({ Vw<Wave> })], 1, m![
                        Experts % SuperGroup,
                        Wave / ({ Vw<Wave> }) = 1 #{!} (Wave / ({ Vw<Wave> })),
                        { Vw<Wave> },
                        Intermediate % 16
                    ]>(0);
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![{ Vw<Wave> } % 8],
                        m![
                            Experts % SuperGroup,
                            Intermediate % 16 / 8,
                            { Vw<Wave> } / 8,
                            Intermediate % 8 / 4,
                            { Vw<Wave> } % 8
                        ],
                        m![Intermediate % 4],
                        _,
                        _,
                    >(mid_sums, out_vw);
                } else {
                    for hg in 0..(SuperGroup::SIZE / 4) {
                        let up_vrf: VrfTensor<
                            f32,
                            Chips,
                            ExpCluster<Experts>,
                            GuKept<Hidden, Intermediate>,
                            m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8,
                                Wave % 8
                            ],
                        > = device
                            .sub
                            .begin(
                                scaled
                                    .view()
                                    .tile::<m![Experts % SuperGroup / 4], 1, m![
                                        Experts % SuperGroup / 4 = 1 # (SuperGroup / 4),
                                        Experts % 4,
                                        Term,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(hg)
                                    .tile::<m![Term], 1, m![
                                        Experts % SuperGroup / 4 = 1 # (SuperGroup / 4),
                                        Experts % 4,
                                        Term = 1 # 2,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(1),
                            )
                            .fetch::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .collect::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .to_vrf();
                        let mid_sums = device
                            .main
                            .begin(
                                scaled
                                    .view()
                                    .tile::<m![Experts % SuperGroup / 4], 1, m![
                                        Experts % SuperGroup / 4 = 1 # (SuperGroup / 4),
                                        Experts % 4,
                                        Term,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(hg)
                                    .tile::<m![Term], 1, m![
                                        Experts % SuperGroup / 4 = 1 # (SuperGroup / 4),
                                        Experts % 4,
                                        Term = 1 # 2,
                                        Intermediate % 16 / 8,
                                        Wave / 8,
                                        Intermediate % 8,
                                        Wave % 8
                                    ]>(0),
                            )
                            .fetch::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .collect::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_narrow_split::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8,
                                Wave % 8 / 4
                            ], m![Wave % 4]>()
                            .vector_silu()
                            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                            .vector_widen_concat::<m![
                                Experts % 4,
                                Intermediate % 16 / 8,
                                Wave / 8,
                                Intermediate % 8
                            ], m![Wave % 8]>()
                            .vector_final();
                        let out_v = out.view_mut().tile::<m![Experts % SuperGroup / 4], 1, m![
                            Experts % SuperGroup / 4 = 1 #{!} (SuperGroup / 4),
                            Experts % 4,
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
                                Experts % 4,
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
                                ds_grp: DmTensorView<
                '_,
                f32,
                Chips,
                ExpCluster<Experts>,
                DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                m![Hidden % ({ Dhb<Hidden, Intermediate> })],
            >|
             -> DownOutGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > {
                let mid_trf: TrfTensor<
                    bf16,
                    Chips,
                    ExpCluster<Experts>,
                    DownSlices<Hidden, Intermediate>,
                    m![Wave % 8],
                    m![Experts % SuperGroup, Wave / 8, Intermediate % 16],
                > = device
                    .sub
                    .begin(mid_local.view())
                    .fetch::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Intermediate % 16]>()
                    .collect::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Intermediate % 16]>(
                    )
                    .to_trf();
                let down_scale_vrf: VrfTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(ds_grp)
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                let mut out: DownOutGrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                > = DmTensor::new();
                let down_sums = device
                        .main
                        .begin(down_codes.view())
                        .fetch::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .fetch_table_lookup::<bf16>()
                        .collect::<m![
                            (
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4
                            ),
                            Hidden % 8 / 4
                        ], m![Hidden % 4, Intermediate % 4]>()
                        .contract_outer::<m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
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
                            DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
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
                >(down_sums, out.view_mut());
                out
            };

            let mut gu_a: GuCodesGrpDm<Experts, Hidden, Intermediate, Chips, ExpCluster<Experts>> =
                DmTensor::new();
            let mut x_a: GatherXGrpDm<Experts, Hidden, Wave, Chips, ExpCluster<Experts>> =
                DmTensor::new();
            let mut down_a: DownCodesGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Chips,
                ExpCluster<Experts>,
            > = DmTensor::new();
            let mut xf8_a: BatchXF8GrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > = DmTensor::new();
            let mut xs_a: XScaleKeptGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                ExpCluster<Experts>,
            > = DmTensor::new();

            let preload_all_scales = |device: &mut Device| {
                // SAFETY: `Experts` splits into `(E / PairGroup, ExpCluster, E % SuperGroup)`.
                let gu_scales_raw: DmTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                    m![
                        Experts / PairGroup,
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16
                    ],
                > = unsafe {
                    gu_scales_all.view().reshape::<Chips, m![
                        Experts / PairGroup,
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Intermediate / 16,
                        Term,
                        Intermediate % 16
                    ]>()
                }
                .to_dm(&mut device.tdma);
                // SAFETY: `I / 16 == (I / GuBlock, I % GuBlock / 16)` preserves slice order.
                let gu_scales_grp: DmTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    GuKept<Hidden, Intermediate>,
                    m![
                        Experts / PairGroup,
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16
                    ],
                > = unsafe { gu_scales_raw.reshape() };

                // SAFETY: `Experts` splits into `(E / PairGroup, ExpCluster, E % SuperGroup)`.
                let down_scales_raw: DmTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    m![
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Experts % SuperGroup,
                        256 / ({ Dhp<Intermediate> }) / SuperGroup / ({ Dgi<Intermediate, Wave> }),
                        1 # ({ Dgi<Intermediate, Wave> })
                    ],
                    m![Experts / PairGroup, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = unsafe {
                    down_scales_all.view().reshape::<Chips, m![
                        Experts / PairGroup,
                        Experts % PairGroup / SuperGroup,
                        Experts % SuperGroup,
                        Hidden / ({ Dhb<Hidden, Intermediate> }),
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>()
                }
                .to_dm(&mut device.tdma);
                // SAFETY: Every `Wave / 8` slice replica holds identical output-block scales.
                let down_scales_grp: DmTensor<
                    f32,
                    Chips,
                    ExpCluster<Experts>,
                    DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                    m![Experts / PairGroup, Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = unsafe { down_scales_raw.reshape() };
                (gu_scales_grp, down_scales_grp)
            };

            if const { Experts::SIZE / PairGroup::SIZE == 1 } {
                let (gu_scales_grp, down_scales_grp) = preload_all_scales(device);
                let g_0 = alias_grp_offs(&g_waves_grp, 0);
                let s_0 = alias_grp_offs(&s_waves_grp, 0);
                load_gu_grp(device, 0, &mut gu_a);
                gather_grp(device, &g_0, &mut x_a);
                load_down_grp(device, 0, &mut down_a);
                quantize_x_grp_into::<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                >(device, &x_a, &mut xf8_a, &mut xs_a);
                let gu_out_0 = run_gu_grp(device, &gu_a, &xf8_a);
                let gs_0 = gu_scales_grp
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Experts % SuperGroup,
                        Term,
                        Intermediate % 16
                    ]>(0)
                    .unpad::<m![Experts % SuperGroup, Term, Intermediate % 16]>();
                let mid_0 = run_swiglu_scaled_grp(device, &gu_out_0, xs_a.view(), gs_0);
                let mid_r_0 = spread_mid_grp_cl::<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    ExpCluster<Experts>,
                >(device, &mid_0);
                let ds_0 = down_scales_grp
                    .view()
                    .tile::<m![Experts / PairGroup], 1, m![
                        Experts / PairGroup = 1 # (Experts / PairGroup),
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ]>(0)
                    .unpad::<m![Hidden % ({ Dhb<Hidden, Intermediate> })]>();
                let dm_0 = run_down_grp(device, &down_a, &mid_r_0, ds_0);
                scatter_grp(device, &mut slot_out, &s_0, dm_0);
            } else {
                let static_threshold = const {
                    let num_pairs = Experts::SIZE / PairGroup::SIZE;
                    if num_pairs >= 16 { 13 } else { num_pairs }
                };
                let mut use_all = if const {
                    (Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE)
                        <= i32::MAX as usize
                        && Experts::SIZE > PairGroup::SIZE
                } {
                    let active_cutoff = const {
                        if Experts::SIZE > 3 * PairGroup::SIZE {
                            Experts::SIZE - 3 * PairGroup::SIZE
                        } else {
                            Experts::SIZE - PairGroup::SIZE
                        }
                    };
                    num_active_val > active_cutoff
                } else {
                    num_active_val > (static_threshold - 1) * PairGroup::SIZE
                };
                if const {
                    (Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE)
                        <= i32::MAX as usize
                        && Experts::SIZE > PairGroup::SIZE
                } {
                    if !use_all {
                        let n_active_grps = num_active_val.div_ceil(PairGroup::SIZE);
                        let active_experts = compact_active_experts_dm::<Experts, Chips, 0>(
                            device,
                            &waves_pair,
                            local_ids,
                        );
                        // SAFETY: `(Experts / 8, Experts % 8) == Experts`.
                        let act_dm: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = unsafe {
                            active_experts
                                .view()
                                .reshape::<Chips, m![Experts / 8, Experts % 8]>()
                        }
                        .to_dm(&mut device.tdma);
                        let clamped_dm: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
                            .main
                            .begin(act_dm.view())
                            .fetch::<m![Experts / 8], m![Experts % 8]>()
                            .collect::<m![Experts / 8], m![Experts % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_clip(ClipBinaryOpI32::Max, 0)
                            .vector_final()
                            .commit_trim::<m![Experts % 8]>()
                            .commit();
                        let scale_clamped = |device: &mut Device,
                                             stride: i32|
                         -> HbmTensor<
                            i32,
                            Chips,
                            m![
                                Experts / PairGroup,
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ],
                        > {
                            let h: HbmTensor<i32, Chips, m![Experts / 8, Experts % 8]> = device
                                .main
                                .begin(clamped_dm.view())
                                .fetch::<m![Experts / 8], m![Experts % 8]>()
                                .collect::<m![Experts / 8], m![Experts % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Zero)
                                .vector_fxp(FxpBinaryOp::MulInt, stride)
                                .vector_final()
                                .commit_trim::<m![Experts % 8]>()
                                .commit::<m![Experts / 8, Experts % 8]>()
                                .to_hbm(&mut device.tdma);
                            // SAFETY: `(E / 8, E % 8) == (E / PairGroup, ExpCluster, E % SuperGroup)`.
                            unsafe { h.reshape() }
                        };
                        let gu_exp_bytes = const { (2 * Intermediate::SIZE * Hidden::SIZE) as i32 };
                        let down_exp_bytes = const { (Hidden::SIZE * Intermediate::SIZE) as i32 };
                        let gs_exp_bytes =
                            const { (2 * Intermediate::SIZE * size_of::<f32>()) as i32 };
                        let ds_exp_bytes = const { (Hidden::SIZE * size_of::<f32>()) as i32 };
                        let wave_row_bytes = const { (Wave::SIZE * size_of::<i32>()) as i32 };
                        let trash_base = const {
                            ((Rows::SIZE * TopK::SIZE) * (Hidden::SIZE * size_of::<bf16>())) as i32
                        };

                        let gu_offs_all = scale_clamped(device, gu_exp_bytes);
                        let down_offs_all = scale_clamped(device, down_exp_bytes);
                        let gs_offs_all = scale_clamped(device, gs_exp_bytes);
                        let ds_offs_all = scale_clamped(device, ds_exp_bytes);
                        // SAFETY: Flat `Experts` byte offsets for `gather_w0` and `scatter_w0`.
                        let w_offs: HbmTensor<i32, Chips, m![Experts]> =
                            unsafe { scale_clamped(device, wave_row_bytes).reshape() };

                        let g_act_dm: DmTensor<
                            i32,
                            Chips,
                            CompactCl,
                            CompactSl<Experts>,
                            m![Wave],
                        > = gather_w0
                            .view()
                            .gather::<m![Experts], m![Wave]>()
                            .by_byte_offsets::<m![Experts]>(&w_offs)
                            .to_dm(&mut device.tdma);
                        let g_act_hbm: HbmTensor<i32, Chips, m![Experts, Wave]> =
                            g_act_dm.to_hbm(&mut device.tdma);
                        // SAFETY: `Experts` splits into `(E / PairGroup, ExpCluster, E % SuperGroup)`.
                        let g_waves_act = unsafe {
                            g_act_hbm.view().reshape::<Chips, m![
                                Experts / PairGroup,
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup,
                                Wave
                            ]>()
                        };

                        let s_act_raw: DmTensor<
                            i32,
                            Chips,
                            CompactCl,
                            CompactSl<Experts>,
                            m![Wave],
                        > = scatter_w0
                            .view()
                            .gather::<m![Experts], m![Wave]>()
                            .by_byte_offsets::<m![Experts]>(&w_offs)
                            .to_dm(&mut device.tdma);
                        let local_dm: ExpertPair<i32, Experts, Chips> =
                            local_ids.to_dm(&mut device.tdma);
                        let n_act_dm: DmTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> =
                            num_active_hbm.to_dm(&mut device.tdma);
                        // SAFETY: Every slice holds the identical `num_active` scalar.
                        let n_act_sl: ExpertRow<i32, Experts, Chips> =
                            unsafe { n_act_dm.reshape() };
                        let n_act_vrf: ExpertRowOp<i32, Experts, Chips> = device
                            .sub
                            .begin(n_act_sl.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                        let slot_diff: ExpertRow<i32, Experts, Chips> = device
                            .main
                            .begin(local_dm.view())
                            .fetch::<m![1], m![1 # 2]>()
                            .collect::<m![1], m![1 # 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_fxp(FxpBinaryOp::SubFxpSat, &n_act_vrf)
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        let keep_mask_dm: ExpertRow<i32, Experts, Chips> = device
                            .main
                            .begin(slot_diff.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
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
                                Branched::imm(MATCHED, -1).imm(NOT_MATCHED, 0),
                            )
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        let keep_mask_vrf: ExpertRowOp<i32, Experts, Chips> = device
                            .sub
                            .begin(keep_mask_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                        let trash_mask_dm: ExpertRow<i32, Experts, Chips> = device
                            .main
                            .begin(slot_diff.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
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
                                Branched::imm(MATCHED, 0).imm(NOT_MATCHED, trash_base),
                            )
                            .vector_final()
                            .commit_trim::<m![1 # 8]>()
                            .commit();
                        let trash_mask_vrf: ExpertRowOp<i32, Experts, Chips> = device
                            .sub
                            .begin(trash_mask_dm.view())
                            .fetch::<m![1], m![1 # 8]>()
                            .collect::<m![1], m![1 # 8]>()
                            .to_vrf();
                        let s_act_masked: DmTensor<
                            i32,
                            Chips,
                            CompactCl,
                            CompactSl<Experts>,
                            m![Wave],
                        > = device
                            .main
                            .begin(s_act_raw.view())
                            .fetch::<m![Wave / 8], m![Wave % 8]>()
                            .collect::<m![Wave / 8], m![Wave % 8]>()
                            .vector_init()
                            .vector_intra_slice_tag(TagMode::Zero)
                            .vector_logic(LogicBinaryOpI32::BitAnd, &keep_mask_vrf)
                            .vector_logic(LogicBinaryOpI32::BitOr, &trash_mask_vrf)
                            .vector_final()
                            .commit_trim::<m![Wave % 8]>()
                            .commit();
                        let s_act_hbm: HbmTensor<i32, Chips, m![Experts, Wave]> =
                            s_act_masked.to_hbm(&mut device.tdma);
                        // SAFETY: `Experts` splits into `(E / PairGroup, ExpCluster, E % SuperGroup)`.
                        let s_waves_act = unsafe {
                            s_act_hbm.view().reshape::<Chips, m![
                                Experts / PairGroup,
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup,
                                Wave
                            ]>()
                        };

                        let alias_exp_offs = |tbl: &HbmTensor<
                            i32,
                            Chips,
                            m![
                                Experts / PairGroup,
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ],
                        >,
                                              g: usize|
                         -> HbmTensor<
                            i32,
                            Chips,
                            m![Experts % PairGroup / SuperGroup, Experts % SuperGroup],
                        > {
                            // SAFETY: `Experts / PairGroup` is outermost, so each group tile is contiguous.
                            unsafe {
                                tbl.view()
                                    .tile::<m![Experts / PairGroup], 1, m![
                                        Experts / PairGroup = 1 # (Experts / PairGroup),
                                        Experts % PairGroup / SuperGroup,
                                        Experts % SuperGroup
                                    ]>(g)
                                    .alias()
                            }
                        };

                        type GuScaleOneDm<E, I, C, Cl> = DmTensor<
                            f32,
                            C,
                            Cl,
                            m![I / 16, 1 # ({ Gp<I> })],
                            m![E % SuperGroup, Term, I % 16],
                        >;
                        type DownScaleOneDm<E, H, I, W, C, Cl> = DmTensor<
                            f32,
                            C,
                            Cl,
                            m![
                                H / ({ Dhb<H, I> }),
                                E % SuperGroup,
                                256 / ({ Dhp<I> }) / SuperGroup / ({ Dgi<I, W> }),
                                1 # ({ Dgi<I, W> })
                            ],
                            m![H % ({ Dhb<H, I> })],
                        >;
                        fn ds_one_view<
                            'a,
                            E: AxisName,
                            H: AxisName,
                            I: AxisName,
                            W: AxisName,
                            C: M,
                            Cl: M,
                        >(
                            ds: &'a DmTensor<
                                f32,
                                C,
                                Cl,
                                m![
                                    H / ({ Dhb<H, I> }),
                                    E % SuperGroup,
                                    256 / ({ Dhp<I> }) / SuperGroup / ({ Dgi<I, W> }),
                                    1 # ({ Dgi<I, W> })
                                ],
                                m![H % ({ Dhb<H, I> })],
                            >,
                        ) -> DmTensorView<
                            'a,
                            f32,
                            C,
                            Cl,
                            DownOutGrpSlices<E, H, I, W>,
                            m![H % ({ Dhb<H, I> })],
                        > {
                            // SAFETY: Every `W / 8` slice replica holds identical output-block scales.
                            unsafe { ds.view().reshape() }
                        }

                        let load_gu_act = |device: &mut Device,
                                           g: usize,
                                           dst: &mut GuCodesGrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Chips,
                            ExpCluster<Experts>,
                        >,
                                           gs_dst: &mut GuScaleOneDm<
                            Experts,
                            Intermediate,
                            Chips,
                            ExpCluster<Experts>,
                        >| {
                            let gs_o = alias_exp_offs(&gs_offs_all, g);
                            gu_scales_all
                            .view()
                            .gather::<m![Experts], m![
                                Intermediate / 16,
                                Term,
                                Intermediate % 16
                            ]>()
                            .by_byte_offsets::<m![
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ]>(&gs_o)
                            .to_dm_view(&mut device.tdma, gs_dst.view_mut());
                            let gu_o = alias_exp_offs(&gu_offs_all, g);
                            gu_codes_all
                            .view()
                            .gather::<m![Experts], m![
                                Intermediate / ({ Gb<Hidden, Intermediate> }),
                                Hidden / 32,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ]>()
                            .by_byte_offsets::<m![
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ]>(&gu_o)
                            .to_dm_view(&mut device.tdma, dst.view_mut());
                        };
                        let load_down_act = |device: &mut Device,
                                             g: usize,
                                             dst: &mut DownCodesGrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Chips,
                            ExpCluster<Experts>,
                        >,
                                             ds_dst: &mut DownScaleOneDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >| {
                            let ds_o = alias_exp_offs(&ds_offs_all, g);
                            down_scales_all
                            .view()
                            .gather::<m![Experts], m![
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>()
                            .by_byte_offsets::<m![
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ]>(&ds_o)
                            .to_dm_view(&mut device.tdma, ds_dst.view_mut());
                            let d_o = alias_exp_offs(&down_offs_all, g);
                            down_codes_all
                            .view()
                            .gather::<m![Experts], m![
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Intermediate / 16,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ]>()
                            .by_byte_offsets::<m![
                                Experts % PairGroup / SuperGroup,
                                Experts % SuperGroup
                            ]>(&d_o)
                            .to_dm_view(&mut device.tdma, dst.view_mut());
                        };

                        let mut gs_a: GuScaleOneDm<
                            Experts,
                            Intermediate,
                            Chips,
                            ExpCluster<Experts>,
                        > = DmTensor::new();
                        let mut ds_a: DownScaleOneDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        > = DmTensor::new();

                        if n_active_grps == 1 {
                            let g_0 = alias_grp_offs(&g_waves_act, 0);
                            let s_0 = alias_grp_offs(&s_waves_act, 0);
                            load_gu_act(device, 0, &mut gu_a, &mut gs_a);
                            gather_grp(device, &g_0, &mut x_a);
                            load_down_act(device, 0, &mut down_a, &mut ds_a);
                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_a, &mut xf8_a, &mut xs_a);
                            let gu_out = run_gu_grp(device, &gu_a, &xf8_a);
                            // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                            let gs_v = unsafe {
                                gs_a.view().reshape::<
                                Chips,
                                ExpCluster<Experts>,
                                GuKept<Hidden, Intermediate>,
                                m![Experts % SuperGroup, Term, Intermediate % 16],
                            >()
                            };
                            let mid = run_swiglu_scaled_grp(device, &gu_out, xs_a.view(), gs_v);
                            let mid_r = spread_mid_grp_cl::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &mid);
                            let dm = run_down_grp(
                                device,
                                &down_a,
                                &mid_r,
                                ds_one_view::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(&ds_a),
                            );
                            scatter_grp(device, &mut slot_out, &s_0, dm);
                        } else if n_active_grps >= 2 {
                            let mut gu_b: GuCodesGrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut x_b: GatherXGrpDm<
                                Experts,
                                Hidden,
                                Wave,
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
                            let mut xf8_b: BatchXF8GrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut xs_b: XScaleKeptGrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut gs_b: GuScaleOneDm<
                                Experts,
                                Intermediate,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut ds_b: DownScaleOneDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();

                            let g_0 = alias_grp_offs(&g_waves_act, 0);
                            let s_0 = alias_grp_offs(&s_waves_act, 0);
                            let g_1 = alias_grp_offs(&g_waves_act, 1);
                            load_gu_act(device, 0, &mut gu_a, &mut gs_a);
                            gather_grp(device, &g_0, &mut x_a);
                            load_down_act(device, 0, &mut down_a, &mut ds_a);
                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_a, &mut xf8_a, &mut xs_a);
                            gather_grp(device, &g_1, &mut x_b);
                            let gu_out_0 = run_gu_grp(device, &gu_a, &xf8_a);
                            // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                            let gs_0_v = unsafe {
                                gs_a.view().reshape::<
                                Chips,
                                ExpCluster<Experts>,
                                GuKept<Hidden, Intermediate>,
                                m![Experts % SuperGroup, Term, Intermediate % 16],
                            >()
                            };
                            let mid_0 =
                                run_swiglu_scaled_grp(device, &gu_out_0, xs_a.view(), gs_0_v);
                            let mid_r_0 = spread_mid_grp_cl::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &mid_0);
                            load_gu_act(device, 1, &mut gu_b, &mut gs_b);
                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_b, &mut xf8_b, &mut xs_b);
                            let dm_0 = run_down_grp(
                                device,
                                &down_a,
                                &mid_r_0,
                                ds_one_view::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(&ds_a),
                            );
                            scatter_grp(device, &mut slot_out, &s_0, dm_0);

                            let pairs =
                                ((n_active_grps - 2) / 2).min(GroupCount::<Experts>::SIZE / 2);
                            for half in 0..pairs {
                                let grp_b = 2 * half + 1;
                                let grp_a_next = 2 * half + 2;
                                let grp_b_next = 2 * half + 3;

                                let g_an = alias_grp_offs(&g_waves_act, grp_a_next);
                                let s_b = alias_grp_offs(&s_waves_act, grp_b);
                                gather_grp(device, &g_an, &mut x_a);
                                load_down_act(device, grp_b, &mut down_b, &mut ds_b);
                                let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                                // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                                let gs_b_v = unsafe {
                                    gs_b.view().reshape::<
                                    Chips,
                                    ExpCluster<Experts>,
                                    GuKept<Hidden, Intermediate>,
                                    m![Experts % SuperGroup, Term, Intermediate % 16],
                                >()
                                };
                                let mid_b =
                                    run_swiglu_scaled_grp(device, &gu_out_b, xs_b.view(), gs_b_v);
                                let mid_r_b = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_b);
                                load_gu_act(device, grp_a_next, &mut gu_a, &mut gs_a);
                                let u_a = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_a);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_a, &mut xf8_a, &mut xs_a
                                );
                                let dm_b = run_down_grp(
                                    device,
                                    &down_b,
                                    &mid_r_b,
                                    ds_one_view::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        ExpCluster<Experts>,
                                    >(&ds_b),
                                );
                                scatter_grp(device, &mut slot_out, &s_b, dm_b);

                                let g_bn = alias_grp_offs(&g_waves_act, grp_b_next);
                                let s_an = alias_grp_offs(&s_waves_act, grp_a_next);
                                gather_grp(device, &g_bn, &mut x_b);
                                load_down_act(device, grp_a_next, &mut down_a, &mut ds_a);
                                let gu_out_a = run_gu_grp(device, &gu_a, &xf8_a);
                                // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                                let gs_a_v = unsafe {
                                    gs_a.view().reshape::<
                                    Chips,
                                    ExpCluster<Experts>,
                                    GuKept<Hidden, Intermediate>,
                                    m![Experts % SuperGroup, Term, Intermediate % 16],
                                >()
                                };
                                let mid_a =
                                    run_swiglu_scaled_grp(device, &gu_out_a, xs_a.view(), gs_a_v);
                                let mid_r_a = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_a);
                                load_gu_act(device, grp_b_next, &mut gu_b, &mut gs_b);
                                let u_b = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_b);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_b, &mut xf8_b, &mut xs_b
                                );
                                let dm_a = run_down_grp(
                                    device,
                                    &down_a,
                                    &mid_r_a,
                                    ds_one_view::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        ExpCluster<Experts>,
                                    >(&ds_a),
                                );
                                scatter_grp(device, &mut slot_out, &s_an, dm_a);
                            }

                            let cur_b = 2 * pairs + 1;
                            if n_active_grps % 2 == 0 {
                                let s_l = alias_grp_offs(&s_waves_act, cur_b);
                                load_down_act(device, cur_b, &mut down_b, &mut ds_b);
                                let gu_out_l = run_gu_grp(device, &gu_b, &xf8_b);
                                // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                                let gs_l_v = unsafe {
                                    gs_b.view().reshape::<
                                    Chips,
                                    ExpCluster<Experts>,
                                    GuKept<Hidden, Intermediate>,
                                    m![Experts % SuperGroup, Term, Intermediate % 16],
                                >()
                                };
                                let mid_l =
                                    run_swiglu_scaled_grp(device, &gu_out_l, xs_b.view(), gs_l_v);
                                let mid_r_l = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_l);
                                let dm_l = run_down_grp(
                                    device,
                                    &down_b,
                                    &mid_r_l,
                                    ds_one_view::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        ExpCluster<Experts>,
                                    >(&ds_b),
                                );
                                scatter_grp(device, &mut slot_out, &s_l, dm_l);
                            } else {
                                let g_last = n_active_grps - 1;
                                let g_ln = alias_grp_offs(&g_waves_act, g_last);
                                let s_cb = alias_grp_offs(&s_waves_act, cur_b);
                                gather_grp(device, &g_ln, &mut x_a);
                                load_down_act(device, cur_b, &mut down_b, &mut ds_b);
                                let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                                // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                                let gs_b_v = unsafe {
                                    gs_b.view().reshape::<
                                    Chips,
                                    ExpCluster<Experts>,
                                    GuKept<Hidden, Intermediate>,
                                    m![Experts % SuperGroup, Term, Intermediate % 16],
                                >()
                                };
                                let mid_b =
                                    run_swiglu_scaled_grp(device, &gu_out_b, xs_b.view(), gs_b_v);
                                let mid_r_b = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_b);
                                load_gu_act(device, g_last, &mut gu_a, &mut gs_a);
                                let u_a = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_a);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_a, &mut xf8_a, &mut xs_a
                                );
                                let dm_b = run_down_grp(
                                    device,
                                    &down_b,
                                    &mid_r_b,
                                    ds_one_view::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        ExpCluster<Experts>,
                                    >(&ds_b),
                                );
                                scatter_grp(device, &mut slot_out, &s_cb, dm_b);

                                let s_ln = alias_grp_offs(&s_waves_act, g_last);
                                load_down_act(device, g_last, &mut down_a, &mut ds_a);
                                let gu_out_l = run_gu_grp(device, &gu_a, &xf8_a);
                                // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)` matches `GuKept`.
                                let gs_l_v = unsafe {
                                    gs_a.view().reshape::<
                                    Chips,
                                    ExpCluster<Experts>,
                                    GuKept<Hidden, Intermediate>,
                                    m![Experts % SuperGroup, Term, Intermediate % 16],
                                >()
                                };
                                let mid_l =
                                    run_swiglu_scaled_grp(device, &gu_out_l, xs_a.view(), gs_l_v);
                                let mid_r_l = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_l);
                                let dm_l = run_down_grp(
                                    device,
                                    &down_a,
                                    &mid_r_l,
                                    ds_one_view::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        ExpCluster<Experts>,
                                    >(&ds_a),
                                );
                                scatter_grp(device, &mut slot_out, &s_ln, dm_l);
                            }
                        }
                    }
                } else if !use_all {
                    let n_active = if has_group_mask {
                        active_groups
                    } else if let Some(ref mut mask) = group_mask {
                        let waves_all = gather_waves_all::<Experts, Chips>(device, &waves_pair);
                        active_group_mask_into::<Experts, Chips>(device, &waves_all, mask)
                    } else {
                        0
                    };
                    if n_active >= static_threshold {
                        use_all = true;
                    } else if let Some(ref mask) = group_mask {
                        let active_grps = compact_active_pair_groups::<Experts, Chips>(
                            device, mask, n_active, local_ids,
                        );
                        let read_grp = |device: &mut Device, idx: usize| -> usize {
                            active_grps
                                .view()
                                .tile::<m![{ Symbol<GroupCount<Experts>> }], 1, m![
                                    { Symbol<GroupCount<Experts>> } =
                                        1 # ({ Symbol<GroupCount<Experts>> }),
                                    1 # 2
                                ]>(idx)
                                .to_spm(&mut device.tdma) as usize
                        };
                        let (gu_scales_grp, down_scales_grp) = preload_all_scales(device);
                        let gu_scale_for = |grp: usize| {
                            gu_scales_grp
                                .view()
                                .tile::<m![Experts / PairGroup], 1, m![
                                    Experts / PairGroup = 1 # (Experts / PairGroup),
                                    Experts % SuperGroup,
                                    Term,
                                    Intermediate % 16
                                ]>(grp)
                                .unpad::<m![Experts % SuperGroup, Term, Intermediate % 16]>()
                        };
                        let down_scale_for = |grp: usize| {
                            down_scales_grp
                                .view()
                                .tile::<m![Experts / PairGroup], 1, m![
                                    Experts / PairGroup = 1 # (Experts / PairGroup),
                                    Hidden % ({ Dhb<Hidden, Intermediate> })
                                ]>(grp)
                                .unpad::<m![Hidden % ({ Dhb<Hidden, Intermediate> })]>()
                        };
                        if n_active == 1 {
                            let g0 = read_grp(device, 0);
                            let g_0 = alias_grp_offs(&g_waves_grp, g0);
                            let s_0 = alias_grp_offs(&s_waves_grp, g0);
                            load_gu_grp(device, g0, &mut gu_a);
                            gather_grp(device, &g_0, &mut x_a);
                            load_down_grp(device, g0, &mut down_a);
                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_a, &mut xf8_a, &mut xs_a);
                            let gu_out = run_gu_grp(device, &gu_a, &xf8_a);
                            let mid = run_swiglu_scaled_grp(
                                device,
                                &gu_out,
                                xs_a.view(),
                                gu_scale_for(g0),
                            );
                            let mid_r = spread_mid_grp_cl::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &mid);
                            let dm = run_down_grp(device, &down_a, &mid_r, down_scale_for(g0));
                            scatter_grp(device, &mut slot_out, &s_0, dm);
                        } else if n_active >= 2 {
                            let mut gu_b: GuCodesGrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut x_b: GatherXGrpDm<
                                Experts,
                                Hidden,
                                Wave,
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
                            let mut xf8_b: BatchXF8GrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();
                            let mut xs_b: XScaleKeptGrpDm<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            > = DmTensor::new();

                            let g0 = read_grp(device, 0);
                            let g1 = read_grp(device, 1);
                            let g_0 = alias_grp_offs(&g_waves_grp, g0);
                            let s_0 = alias_grp_offs(&s_waves_grp, g0);
                            let g_1 = alias_grp_offs(&g_waves_grp, g1);
                            load_gu_grp(device, g0, &mut gu_a);
                            gather_grp(device, &g_0, &mut x_a);
                            load_down_grp(device, g0, &mut down_a);

                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_a, &mut xf8_a, &mut xs_a);
                            gather_grp(device, &g_1, &mut x_b);
                            let gu_out_0 = run_gu_grp(device, &gu_a, &xf8_a);
                            let mid_0 = run_swiglu_scaled_grp(
                                device,
                                &gu_out_0,
                                xs_a.view(),
                                gu_scale_for(g0),
                            );
                            let mid_r_0 = spread_mid_grp_cl::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &mid_0);
                            load_gu_grp(device, g1, &mut gu_b);
                            quantize_x_grp_into::<
                                Experts,
                                Hidden,
                                Intermediate,
                                Wave,
                                Chips,
                                ExpCluster<Experts>,
                            >(device, &x_b, &mut xf8_b, &mut xs_b);
                            let dm_0 = run_down_grp(device, &down_a, &mid_r_0, down_scale_for(g0));
                            scatter_grp(device, &mut slot_out, &s_0, dm_0);

                            let pairs = ((n_active - 2) / 2).min(GroupCount::<Experts>::SIZE / 2);
                            for half in 0..pairs {
                                let grp_b = read_grp(device, 2 * half + 1);
                                let grp_a_next = read_grp(device, 2 * half + 2);
                                let g_an = alias_grp_offs(&g_waves_grp, grp_a_next);
                                let s_b = alias_grp_offs(&s_waves_grp, grp_b);

                                gather_grp(device, &g_an, &mut x_a);
                                load_down_grp(device, grp_b, &mut down_b);
                                let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                                let mid_b = run_swiglu_scaled_grp(
                                    device,
                                    &gu_out_b,
                                    xs_b.view(),
                                    gu_scale_for(grp_b),
                                );
                                let mid_r_b = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_b);
                                load_gu_grp(device, grp_a_next, &mut gu_a);
                                let u_a = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_a);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_a, &mut xf8_a, &mut xs_a
                                );
                                let dm_b =
                                    run_down_grp(device, &down_b, &mid_r_b, down_scale_for(grp_b));
                                scatter_grp(device, &mut slot_out, &s_b, dm_b);

                                let grp_b_next = read_grp(device, 2 * half + 3);
                                let g_bn = alias_grp_offs(&g_waves_grp, grp_b_next);
                                let s_an = alias_grp_offs(&s_waves_grp, grp_a_next);
                                gather_grp(device, &g_bn, &mut x_b);
                                load_down_grp(device, grp_a_next, &mut down_a);
                                let gu_out_a = run_gu_grp(device, &gu_a, &xf8_a);
                                let mid_a = run_swiglu_scaled_grp(
                                    device,
                                    &gu_out_a,
                                    xs_a.view(),
                                    gu_scale_for(grp_a_next),
                                );
                                let mid_r_a = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_a);
                                load_gu_grp(device, grp_b_next, &mut gu_b);
                                let u_b = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_b);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_b, &mut xf8_b, &mut xs_b
                                );
                                let dm_a = run_down_grp(
                                    device,
                                    &down_a,
                                    &mid_r_a,
                                    down_scale_for(grp_a_next),
                                );
                                scatter_grp(device, &mut slot_out, &s_an, dm_a);
                            }

                            let cur_b = read_grp(device, 2 * pairs + 1);
                            if n_active % 2 == 0 {
                                let s_l = alias_grp_offs(&s_waves_grp, cur_b);
                                load_down_grp(device, cur_b, &mut down_b);
                                let gu_out_l = run_gu_grp(device, &gu_b, &xf8_b);
                                let mid_l = run_swiglu_scaled_grp(
                                    device,
                                    &gu_out_l,
                                    xs_b.view(),
                                    gu_scale_for(cur_b),
                                );
                                let mid_r_l = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_l);
                                let dm_l =
                                    run_down_grp(device, &down_b, &mid_r_l, down_scale_for(cur_b));
                                scatter_grp(device, &mut slot_out, &s_l, dm_l);
                            } else {
                                let g_last = read_grp(device, n_active - 1);
                                let g_ln = alias_grp_offs(&g_waves_grp, g_last);
                                let s_cb = alias_grp_offs(&s_waves_grp, cur_b);
                                gather_grp(device, &g_ln, &mut x_a);
                                load_down_grp(device, cur_b, &mut down_b);
                                let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                                let mid_b = run_swiglu_scaled_grp(
                                    device,
                                    &gu_out_b,
                                    xs_b.view(),
                                    gu_scale_for(cur_b),
                                );
                                let mid_r_b = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_b);
                                load_gu_grp(device, g_last, &mut gu_a);
                                let u_a = unpack_x_grp::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &x_a);
                                quantize_unpacked_into::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(
                                    device, &u_a, &mut xf8_a, &mut xs_a
                                );
                                let dm_b =
                                    run_down_grp(device, &down_b, &mid_r_b, down_scale_for(cur_b));
                                scatter_grp(device, &mut slot_out, &s_cb, dm_b);

                                let s_ln = alias_grp_offs(&s_waves_grp, g_last);
                                load_down_grp(device, g_last, &mut down_a);
                                let gu_out_l = run_gu_grp(device, &gu_a, &xf8_a);
                                let mid_l = run_swiglu_scaled_grp(
                                    device,
                                    &gu_out_l,
                                    xs_a.view(),
                                    gu_scale_for(g_last),
                                );
                                let mid_r_l = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    ExpCluster<Experts>,
                                >(device, &mid_l);
                                let dm_l =
                                    run_down_grp(device, &down_a, &mid_r_l, down_scale_for(g_last));
                                scatter_grp(device, &mut slot_out, &s_ln, dm_l);
                            }
                        }
                    }
                }
                if use_all {
                    let (gu_scales_grp, down_scales_grp) = preload_all_scales(device);
                    let gu_scale_for = |grp: usize| {
                        gu_scales_grp
                            .view()
                            .tile::<m![Experts / PairGroup], 1, m![
                                Experts / PairGroup = 1 # (Experts / PairGroup),
                                Experts % SuperGroup,
                                Term,
                                Intermediate % 16
                            ]>(grp)
                            .unpad::<m![Experts % SuperGroup, Term, Intermediate % 16]>()
                    };
                    let down_scale_for = |grp: usize| {
                        down_scales_grp
                            .view()
                            .tile::<m![Experts / PairGroup], 1, m![
                                Experts / PairGroup = 1 # (Experts / PairGroup),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>(grp)
                            .unpad::<m![Hidden % ({ Dhb<Hidden, Intermediate> })]>()
                    };

                    let mut gu_b: GuCodesGrpDm<
                        Experts,
                        Hidden,
                        Intermediate,
                        Chips,
                        ExpCluster<Experts>,
                    > = DmTensor::new();
                    let mut x_b: GatherXGrpDm<Experts, Hidden, Wave, Chips, ExpCluster<Experts>> =
                        DmTensor::new();
                    let mut down_b: DownCodesGrpDm<
                        Experts,
                        Hidden,
                        Intermediate,
                        Chips,
                        ExpCluster<Experts>,
                    > = DmTensor::new();
                    let mut xf8_b: BatchXF8GrpDm<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    > = DmTensor::new();
                    let mut xs_b: XScaleKeptGrpDm<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    > = DmTensor::new();

                    let g_0 = alias_grp_offs(&g_waves_grp, 0);
                    let s_0 = alias_grp_offs(&s_waves_grp, 0);
                    let g_1 = alias_grp_offs(&g_waves_grp, 1);
                    load_gu_grp(device, 0, &mut gu_a);
                    gather_grp(device, &g_0, &mut x_a);
                    load_down_grp(device, 0, &mut down_a);

                    quantize_x_grp_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &x_a, &mut xf8_a, &mut xs_a);
                    gather_grp(device, &g_1, &mut x_b);
                    let gu_out_0 = run_gu_grp(device, &gu_a, &xf8_a);
                    let mid_0 =
                        run_swiglu_scaled_grp(device, &gu_out_0, xs_a.view(), gu_scale_for(0));
                    let mid_r_0 = spread_mid_grp_cl::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &mid_0);
                    load_gu_grp(device, 1, &mut gu_b);
                    quantize_x_grp_into::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &x_b, &mut xf8_b, &mut xs_b);
                    let dm_0 = run_down_grp(device, &down_a, &mid_r_0, down_scale_for(0));
                    scatter_grp(device, &mut slot_out, &s_0, dm_0);

                    let num_pairs = Experts::SIZE / PairGroup::SIZE;
                    for half in 0..(num_pairs / 2 - 1) {
                        let grp_b = 2 * half + 1;
                        let grp_a_next = 2 * half + 2;
                        let grp_b_next = 2 * half + 3;

                        let g_an = alias_grp_offs(&g_waves_grp, grp_a_next);
                        let s_b = alias_grp_offs(&s_waves_grp, grp_b);
                        gather_grp(device, &g_an, &mut x_a);
                        load_down_grp(device, grp_b, &mut down_b);
                        let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                        let mid_b = run_swiglu_scaled_grp(
                            device,
                            &gu_out_b,
                            xs_b.view(),
                            gu_scale_for(grp_b),
                        );
                        let mid_r_b = spread_mid_grp_cl::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &mid_b);
                        load_gu_grp(device, grp_a_next, &mut gu_a);
                        let u_a = unpack_x_grp::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &x_a);
                        quantize_unpacked_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &u_a, &mut xf8_a, &mut xs_a);
                        let dm_b = run_down_grp(device, &down_b, &mid_r_b, down_scale_for(grp_b));
                        scatter_grp(device, &mut slot_out, &s_b, dm_b);

                        let g_bn = alias_grp_offs(&g_waves_grp, grp_b_next);
                        let s_an = alias_grp_offs(&s_waves_grp, grp_a_next);
                        gather_grp(device, &g_bn, &mut x_b);
                        load_down_grp(device, grp_a_next, &mut down_a);
                        let gu_out_a = run_gu_grp(device, &gu_a, &xf8_a);
                        let mid_a = run_swiglu_scaled_grp(
                            device,
                            &gu_out_a,
                            xs_a.view(),
                            gu_scale_for(grp_a_next),
                        );
                        let mid_r_a = spread_mid_grp_cl::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &mid_a);
                        load_gu_grp(device, grp_b_next, &mut gu_b);
                        let u_b = unpack_x_grp::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &x_b);
                        quantize_unpacked_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            ExpCluster<Experts>,
                        >(device, &u_b, &mut xf8_b, &mut xs_b);
                        let dm_a =
                            run_down_grp(device, &down_a, &mid_r_a, down_scale_for(grp_a_next));
                        scatter_grp(device, &mut slot_out, &s_an, dm_a);
                    }

                    let last_grp = num_pairs - 1;
                    let s_l = alias_grp_offs(&s_waves_grp, last_grp);
                    load_down_grp(device, last_grp, &mut down_b);
                    let gu_out_l = run_gu_grp(device, &gu_b, &xf8_b);
                    let mid_l = run_swiglu_scaled_grp(
                        device,
                        &gu_out_l,
                        xs_b.view(),
                        gu_scale_for(last_grp),
                    );
                    let mid_r_l = spread_mid_grp_cl::<
                        Experts,
                        Hidden,
                        Intermediate,
                        Wave,
                        Chips,
                        ExpCluster<Experts>,
                    >(device, &mid_l);
                    let dm_l = run_down_grp(device, &down_b, &mid_r_l, down_scale_for(last_grp));
                    scatter_grp(device, &mut slot_out, &s_l, dm_l);
                }
            }
        } else if const {
            Rows::SIZE <= 64
                && !((Experts::SIZE - 1) * (2 * Intermediate::SIZE * Hidden::SIZE)
                    <= i32::MAX as usize
                    && Experts::SIZE > PairGroup::SIZE)
        } {
            if max_waves_val == 1 && num_active_val > 0 {
                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                let src_row_w0_view = unsafe {
                    src_row_dm
                .view()
                .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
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
                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                let scatter_w0_view = unsafe {
                    scatter_dm
                .view()
                .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
                }
                .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                    { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                    Wave
                ]>(0);
                let scatter_w0: HbmTensor<i32, Chips, m![Experts, Wave]> = device
                    .main
                    .begin(scatter_w0_view)
                    .fetch::<m![Wave / 8], m![Wave % 8]>()
                    .collect::<m![Wave / 8], m![Wave % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![Wave % 8]>()
                    .commit::<m![Wave]>()
                    .to_hbm(&mut device.tdma);
                let waves_hbm: HbmTensor<i32, Chips, m![Experts, 1 # 2]> =
                    waves_pair.to_hbm(&mut device.tdma);
                let work_experts =
                    compact_active_experts::<Experts, Chips, 0>(device, &waves_hbm, local_ids);

                type PairCl = m![ClusterHalf];
                type GuQuantOne<H, I, W> = Quantization<
                    m![W, H % 32 / 8],
                    m![W, H % 32 / 4],
                    H,
                    m![W],
                    GuScaleCopySlices<H, I>,
                    m![1],
                    m![W],
                >;

                let load_expert_into_cluster =
                    |device: &mut Device,
                     e: usize,
                     cl: usize,
                     gu_dst: &mut GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                     down_dst: &mut DownCodesDm<Hidden, Intermediate, Chips, PairCl>,
                     gs_dst: &mut DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    >,
                     ds_dst: &mut DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    >,
                     g_dst: &mut HbmTensor<i32, Chips, m![ClusterHalf, Wave]>,
                     s_dst: &mut HbmTensor<i32, Chips, m![ClusterHalf, Wave]>| {
                        gu_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / ({ Gb<Hidden, Intermediate> }),
                                Hidden / 32,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ]>(e)
                            .to_dm_view(
                                &mut device.tdma,
                                gu_dst
                                    .view_mut()
                                    .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                            );
                        down_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Intermediate / 16,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ]>(e)
                            .to_dm_view(
                                &mut device.tdma,
                                down_dst
                                    .view_mut()
                                    .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                            );
                        gu_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / 16,
                                Term,
                                Intermediate % 16
                            ]>(e)
                            .to_dm_view(
                                &mut device.tdma,
                                gs_dst
                                    .view_mut()
                                    .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                            );
                        down_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>(e)
                            .to_dm_view(
                                &mut device.tdma,
                                ds_dst
                                    .view_mut()
                                    .cluster_tile::<PairCl, 1, m![ClusterHalf = 1 #{!} 2]>(cl),
                            );
                        gather_w0
                            .view()
                            .tile::<m![Experts], 1, m![Experts = 1 # Experts, Wave]>(e)
                            .to_hbm_view(
                                &mut device.tdma,
                                g_dst
                                    .view_mut()
                                    .tile::<m![ClusterHalf], 1, m![ClusterHalf = 1 #{!} 2, Wave]>(
                                        cl,
                                    ),
                            );
                        scatter_w0
                            .view()
                            .tile::<m![Experts], 1, m![Experts = 1 # Experts, Wave]>(e)
                            .to_hbm_view(
                                &mut device.tdma,
                                s_dst
                                    .view_mut()
                                    .tile::<m![ClusterHalf], 1, m![ClusterHalf = 1 #{!} 2, Wave]>(
                                        cl,
                                    ),
                            );
                    };

                let run_pair_compute = |device: &mut Device,
                                        gu_p: &GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                                        down_p: &DownCodesDm<
                    Hidden,
                    Intermediate,
                    Chips,
                    PairCl,
                >,
                                        gs_raw: &DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                    m![Term, Intermediate % 16],
                >,
                                        ds_p: &DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                >,
                                        x_p: &BatchXDm<Hidden, Wave, Chips, PairCl>,
                                        s_p: &HbmTensor<i32, Chips, m![ClusterHalf, Wave]>,
                                        gu_out_p: &mut GuOutDm<
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    PairCl,
                >,
                                        down_out_p: &mut DownOutDm<
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    PairCl,
                >,
                                        slot_out: &mut HbmTensor<
                    bf16,
                    Chips,
                    m![{ Sc<Rows, TopK> }, Hidden],
                >| {
                    // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)`.
                    let gs_dm: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![Term, Intermediate % 16],
                    > = unsafe { gs_raw.view().reshape() };
                    let s_vrf: GuScaleVrf<Hidden, Intermediate, Chips, PairCl> = device
                        .sub
                        .begin(gs_dm)
                        .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .to_vrf();
                    let ds_vrf: DownScaleVrf<Hidden, Intermediate, Wave, Chips, PairCl> = device
                    .sub
                    .begin(ds_p.view())
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                    // SAFETY: Each `I / Gb` block replica holds identical gathered rows.
                    let bx_p: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave, Hidden % 32],
                    > = unsafe { x_p.view().reshape() };
                    let mut xs_rep: DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuScaleCopySlices<Hidden, Intermediate>,
                        m![1, Wave / 2, Wave % 2],
                    > = DmTensor::new();
                    GuQuantOne::<Hidden, Intermediate, Wave>::scales_f32(
                        &mut device.main,
                        bx_p.clone(),
                    )
                    .commit_view(xs_rep.view_mut());
                    // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
                    let xs_s: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave],
                    > = unsafe { xs_rep.view().reshape() };
                    let x_fac: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuSlices<Hidden, Intermediate>,
                        m![Wave / 8, Wave % 8],
                    > = device
                        .sub
                        .begin(xs_s)
                        .fetch::<m![Wave / 8], m![Wave % 8]>()
                        .collect::<m![Wave / 8], m![Wave % 8]>()
                        .to_vrf();
                    let mut x_f8: BatchXF8Dm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();
                    GuQuantOne::<Hidden, Intermediate, Wave>::rows(&mut device.main, bx_p, &x_fac)
                        .commit_view(x_f8.view_mut());
                    // SAFETY: `(1, Wave / 2, Wave % 2) == Wave`.
                    let xs_flat: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        PairCl,
                        GuScaleCopySlices<Hidden, Intermediate>,
                        m![Wave],
                    > = unsafe { xs_rep.view().reshape() };
                    let mut xs_kept: XScaleKeptDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        DmTensor::new();
                    xs_flat
                        .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
                        ]>(0)
                        .to_dm_view(&mut device.tdma, xs_kept.view_mut());
                    let x_trf = load_x_f8_trf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                        device,
                        x_f8.view(),
                    );
                    let a_vrf = load_gu_act_scale_vrf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                        device,
                        xs_kept.view(),
                    );
                    contract_gu_main::<Hidden, Intermediate, Wave, Chips, PairCl, _>(
                        device,
                        gu_p.view(),
                        &x_trf,
                        &s_vrf,
                        &a_vrf,
                        gu_out_p.view_mut(),
                    );
                    let up_vrf: VrfTensor<
                        f32,
                        Chips,
                        PairCl,
                        GuKept<Hidden, Intermediate>,
                        m![Wave, Intermediate % 16 / 8, Intermediate % 8],
                    > = device
                        .sub
                        .begin(gu_out_p.view().tile::<m![Term], 1, m![
                            Term = 1 # 2,
                            Wave,
                            Intermediate % 16
                        ]>(1))
                        .fetch::<m![Wave], m![Intermediate % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .to_vrf();
                    let mid_kept: MidDm<Hidden, Intermediate, Wave, Chips, PairCl> = device
                    .main
                    .begin(gu_out_p.view().tile::<m![Term], 1, m![
                        Term = 1 # 2,
                        Wave,
                        Intermediate % 16
                    ]>(0))
                    .fetch::<m![Wave], m![Intermediate % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![Wave, Intermediate % 16 / 4], m![Intermediate % 4]>()
                    .vector_silu()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                    .vector_widen_concat::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Intermediate % 8 # 16]>()
                    .commit_trim::<m![Intermediate % 8]>()
                    .commit();
                    // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
                    let mid_cl: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Wave, Intermediate % 16],
                    > = unsafe { mid_kept.view().reshape() };
                    let mut mid_local_raw: DmTensor<
                        bf16,
                        Chips,
                        PairCl,
                        m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
                        m![Wave, Intermediate % 16],
                    > = DmTensor::new();
                    mid_cl.to_dm_view(&mut device.tdma, mid_local_raw.view_mut());
                    // SAFETY: `256 / Di16 == DownHParts`, matching `DownSlices`.
                    let mid_local: MidLocalDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                        unsafe { mid_local_raw.reshape() };
                    let mid_trf = load_mid_trf::<Hidden, Intermediate, Wave, Chips, PairCl>(
                        device,
                        mid_local.view(),
                    );
                    contract_down_scaled_main::<Hidden, Intermediate, Wave, Chips, PairCl, _>(
                        device,
                        down_p.view(),
                        &mid_trf,
                        &ds_vrf,
                        down_out_p.view_mut(),
                    );
                    slot_out
                        .view_mut()
                        .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                        .by_byte_offsets::<m![ClusterHalf, Wave]>(s_p.view())
                        .from_dm_view(&mut device.tdma, down_out_p.view());
                };

                let mut gu_a: GuCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                let mut down_a: DownCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                let mut gs_a: DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                    m![Term, Intermediate % 16],
                > = DmTensor::new();
                let mut ds_a: DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = DmTensor::new();
                let mut g_a = HbmTensor::<i32, Chips, m![ClusterHalf, Wave]>::new();
                let mut s_a = HbmTensor::<i32, Chips, m![ClusterHalf, Wave]>::new();
                let mut x_a: BatchXDm<Hidden, Wave, Chips, PairCl> = DmTensor::new();

                let mut gu_b: GuCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                let mut down_b: DownCodesDm<Hidden, Intermediate, Chips, PairCl> = DmTensor::new();
                let mut gs_b: DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                    m![Term, Intermediate % 16],
                > = DmTensor::new();
                let mut ds_b: DmTensor<
                    f32,
                    Chips,
                    PairCl,
                    DownOutSlices<Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                > = DmTensor::new();
                let mut g_b = HbmTensor::<i32, Chips, m![ClusterHalf, Wave]>::new();
                let mut s_b = HbmTensor::<i32, Chips, m![ClusterHalf, Wave]>::new();
                let mut x_b: BatchXDm<Hidden, Wave, Chips, PairCl> = DmTensor::new();

                let mut gu_out_p: GuOutDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                    DmTensor::new();
                let mut down_out_p: DownOutDm<Hidden, Intermediate, Wave, Chips, PairCl> =
                    DmTensor::new();

                let stage_pair =
                    |device: &mut Device,
                     p: usize,
                     gu_dst: &mut GuCodesDm<Hidden, Intermediate, Chips, PairCl>,
                     down_dst: &mut DownCodesDm<Hidden, Intermediate, Chips, PairCl>,
                     gs_dst: &mut DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    >,
                     ds_dst: &mut DmTensor<
                        f32,
                        Chips,
                        PairCl,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    >,
                     g_dst: &mut HbmTensor<i32, Chips, m![ClusterHalf, Wave]>,
                     s_dst: &mut HbmTensor<i32, Chips, m![ClusterHalf, Wave]>,
                     x_dst: &mut BatchXDm<Hidden, Wave, Chips, PairCl>| {
                        let e0 = work_experts
                            .view()
                            .tile::<m![Experts], 1, m![Experts = 1 # Experts]>(2 * p)
                            .to_spm(&mut device.tdma) as usize;
                        let e1 = work_experts
                            .view()
                            .tile::<m![Experts], 1, m![Experts = 1 # Experts]>(2 * p + 1)
                            .to_spm(&mut device.tdma) as usize;
                        load_expert_into_cluster(
                            device, e0, 0, gu_dst, down_dst, gs_dst, ds_dst, g_dst, s_dst,
                        );
                        load_expert_into_cluster(
                            device, e1, 1, gu_dst, down_dst, gs_dst, ds_dst, g_dst, s_dst,
                        );
                        x.view()
                            .gather::<m![Rows], m![Hidden]>()
                            .by_byte_offsets::<m![ClusterHalf, Wave]>(g_dst)
                            .to_dm_view(&mut device.tdma, x_dst.view_mut());
                    };

                let num_active = num_active_hbm.extent::<m![Experts]>();
                let full_pairs = num_active / 2;
                if full_pairs > 0 {
                    stage_pair(
                        device,
                        0,
                        &mut gu_a,
                        &mut down_a,
                        &mut gs_a,
                        &mut ds_a,
                        &mut g_a,
                        &mut s_a,
                        &mut x_a,
                    );
                    let pair_loops = (full_pairs - 1) / 2;
                    for half in 0..pair_loops {
                        let p_b = 2 * half + 1;
                        let p_a_next = 2 * half + 2;
                        stage_pair(
                            device,
                            p_b,
                            &mut gu_b,
                            &mut down_b,
                            &mut gs_b,
                            &mut ds_b,
                            &mut g_b,
                            &mut s_b,
                            &mut x_b,
                        );
                        run_pair_compute(
                            device,
                            &gu_a,
                            &down_a,
                            &gs_a,
                            &ds_a,
                            &x_a,
                            &s_a,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                        stage_pair(
                            device,
                            p_a_next,
                            &mut gu_a,
                            &mut down_a,
                            &mut gs_a,
                            &mut ds_a,
                            &mut g_a,
                            &mut s_a,
                            &mut x_a,
                        );
                        run_pair_compute(
                            device,
                            &gu_b,
                            &down_b,
                            &gs_b,
                            &ds_b,
                            &x_b,
                            &s_b,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                    }
                    if full_pairs % 2 == 0 {
                        stage_pair(
                            device,
                            full_pairs - 1,
                            &mut gu_b,
                            &mut down_b,
                            &mut gs_b,
                            &mut ds_b,
                            &mut g_b,
                            &mut s_b,
                            &mut x_b,
                        );
                        run_pair_compute(
                            device,
                            &gu_a,
                            &down_a,
                            &gs_a,
                            &ds_a,
                            &x_a,
                            &s_a,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                        run_pair_compute(
                            device,
                            &gu_b,
                            &down_b,
                            &gs_b,
                            &ds_b,
                            &x_b,
                            &s_b,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                    } else {
                        run_pair_compute(
                            device,
                            &gu_a,
                            &down_a,
                            &gs_a,
                            &ds_a,
                            &x_a,
                            &s_a,
                            &mut gu_out_p,
                            &mut down_out_p,
                            &mut slot_out,
                        );
                    }
                }
                if num_active % 2 == 1 {
                    let e_last = work_experts
                        .view()
                        .tile::<m![Experts], 1, m![Experts = 1 # Experts]>(num_active - 1)
                        .to_spm(&mut device.tdma) as usize;
                    let trash_off = const {
                        (Rows::SIZE * TopK::SIZE * Hidden::SIZE * size_of::<bf16>()) as i32
                    };
                    load_expert_into_cluster(
                        device,
                        e_last,
                        0,
                        &mut gu_a,
                        &mut down_a,
                        &mut gs_a,
                        &mut ds_a,
                        &mut g_a,
                        &mut s_a,
                    );
                    load_expert_into_cluster(
                        device,
                        e_last,
                        1,
                        &mut gu_a,
                        &mut down_a,
                        &mut gs_a,
                        &mut ds_a,
                        &mut g_a,
                        &mut s_a,
                    );
                    let trash_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Wave]> = device
                        .main
                        .begin(
                            scatter_w0
                                .view()
                                .tile::<m![Experts], 1, m![Experts = 1 # Experts, Wave]>(e_last)
                                .to_dm::<Cluster, m![1 # 256], m![Wave]>(&mut device.tdma)
                                .view(),
                        )
                        .fetch::<m![Wave / 8], m![Wave % 8]>()
                        .collect::<m![Wave / 8], m![Wave % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                        .vector_logic(LogicBinaryOpI32::BitOr, trash_off)
                        .vector_final()
                        .commit_trim::<m![Wave % 8]>()
                        .commit();
                    trash_dm.view().to_hbm_view(
                        &mut device.tdma,
                        s_a.view_mut()
                            .tile::<m![ClusterHalf], 1, m![ClusterHalf = 1 #{!} 2, Wave]>(1),
                    );
                    x.view()
                        .gather::<m![Rows], m![Hidden]>()
                        .by_byte_offsets::<m![ClusterHalf, Wave]>(&g_a)
                        .to_dm_view(&mut device.tdma, x_a.view_mut());
                    run_pair_compute(
                        device,
                        &gu_a,
                        &down_a,
                        &gs_a,
                        &ds_a,
                        &x_a,
                        &s_a,
                        &mut gu_out_p,
                        &mut down_out_p,
                        &mut slot_out,
                    );
                }
            }
        }

        if max_waves_val > 1 || (!run_supergroup && num_active_val > 0 && const { Rows::SIZE > 64 })
        {
            let wave_start: usize = if run_supergroup { 1 } else { 0 };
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
            let waves_hbm: HbmTensor<i32, Chips, m![Experts, 1 # 2]> =
                waves_pair.to_hbm(&mut device.tdma);
            let mut gather_all =
                HbmTensor::<i32, Chips, m![Experts, { Mw<Rows, Wave> }, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                gather_dm
                    .view()
                    .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .to_hbm_view(&mut device.tdma, gather_all.view_mut());
            let mut scatter_all =
                HbmTensor::<i32, Chips, m![Experts, { Mw<Rows, Wave> }, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                scatter_dm
                    .view()
                    .reshape::<Chips, CompactCl, CompactSl<Experts>, m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .to_hbm_view(&mut device.tdma, scatter_all.view_mut());
            let mut num_work_hbm = HbmTensor::<i32, Chips, m![1]>::new();
            let mut mask_waves_hbm = HbmTensor::<i32, Chips, m![Experts, 1 # 2]>::new();
            if run_supergroup {
                let shift_one_wave = |device: &mut Device,
                                      src: &ExpertPacked<i32, Experts, Rows, Chips>|
                 -> ExpertPacked<i32, Experts, Rows, Chips> {
                    let mut out = fill_packed(device, src, 0);
                    copy_dm_span::<i32, Chips, Experts, m![Rows / 8], m![Rows % 8]>(
                        device,
                        &src.view(),
                        &mut out,
                        Wave::SIZE / 8,
                        0,
                        Rows::SIZE / 8 - Wave::SIZE / 8,
                    );
                    out
                };
                // Shift wave 1.. left to 0.. so 16-wave groups stay aligned in HBM.
                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                let g_in: ExpertPacked<i32, Experts, Rows, Chips> = unsafe {
                    gather_all
                        .view()
                        .reshape::<Chips, m![Experts, Rows / 8, Rows % 8]>()
                }
                .to_dm(&mut device.tdma);
                let g_sh = shift_one_wave(device, &g_in);
                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                unsafe {
                    g_sh.view()
                        .reshape::<Chips, CompactCl, CompactSl<Experts>, m![
                            { Mw<Rows, Wave> },
                            Wave
                        ]>()
                }
                .to_hbm_view(&mut device.tdma, gather_all.view_mut());

                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                let s_in: ExpertPacked<i32, Experts, Rows, Chips> = unsafe {
                    scatter_all
                        .view()
                        .reshape::<Chips, m![Experts, Rows / 8, Rows % 8]>()
                }
                .to_dm(&mut device.tdma);
                let s_sh = shift_one_wave(device, &s_in);
                // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
                unsafe {
                    s_sh.view()
                        .reshape::<Chips, CompactCl, CompactSl<Experts>, m![
                            { Mw<Rows, Wave> },
                            Wave
                        ]>()
                }
                .to_hbm_view(&mut device.tdma, scatter_all.view_mut());

                num_overflow_hbm
                    .view()
                    .to_hbm_view(&mut device.tdma, num_work_hbm.view_mut());
                let w_dm: ExpertPair<i32, Experts, Chips> = waves_hbm.to_dm(&mut device.tdma);
                let shifted: ExpertPair<i32, Experts, Chips> = device
                    .main
                    .begin(w_dm.view())
                    .fetch::<m![1], m![1 # 2]>()
                    .collect::<m![1], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, 1)
                    .vector_final()
                    .commit_trim::<m![1 # 2]>()
                    .commit();
                shifted
                    .view()
                    .to_hbm_view(&mut device.tdma, mask_waves_hbm.view_mut());
            } else {
                num_active_hbm
                    .view()
                    .to_hbm_view(&mut device.tdma, num_work_hbm.view_mut());
                waves_hbm
                    .view()
                    .to_hbm_view(&mut device.tdma, mask_waves_hbm.view_mut());
            }
            let work_experts =
                compact_active_experts::<Experts, Chips, 0>(device, &mask_waves_hbm, local_ids);
            let num_work = num_work_hbm.extent::<m![Experts]>();
            type WgDownOutDm<H, I, W, C> = DmTensor<
                bf16,
                C,
                WaveCluster,
                DownOutSlices<H, I, WgBatch<I, W>>,
                m![{ Wgs<I, W> }, ({ Wgb<I, W> }) % 8, H % ({ Dhb<H, I> })],
            >;

            let mut gu_buf: GuCodesDm<Hidden, Intermediate, Chips, BothClusters> = DmTensor::new();
            let mut down_buf: DownCodesDm<Hidden, Intermediate, Chips, BothClusters> =
                DmTensor::new();
            let mut x_a: GatherXGrpDm<Experts, Hidden, Wave, Chips, WaveCluster> = DmTensor::new();
            let mut x_b: GatherXGrpDm<Experts, Hidden, Wave, Chips, WaveCluster> = DmTensor::new();
            let mut g_a = HbmTensor::<
                i32,
                Chips,
                m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut g_b = HbmTensor::<
                i32,
                Chips,
                m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut s_a = HbmTensor::<
                i32,
                Chips,
                m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut s_b = HbmTensor::<
                i32,
                Chips,
                m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >::new();
            let mut x_buf: BatchXDm<Hidden, Wave, Chips, Cluster> = DmTensor::new();
            let mut gu_out_buf: GuOutDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                DmTensor::new();
            let mut down_out_buf: DownOutDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                DmTensor::new();
            let mut g_buf = HbmTensor::<i32, Chips, m![Wave]>::new();
            let mut s_buf = HbmTensor::<i32, Chips, m![Wave]>::new();

            let gather_wg =
            |device: &mut Device,
             g_offs: &HbmTensor<
                i32,
                Chips,
                m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
            >,
             dst: &mut GatherXGrpDm<Experts, Hidden, Wave, Chips, WaveCluster>| {
                x.view()
                    .gather::<m![Rows], m![Hidden]>()
                    .by_byte_offsets::<m![PairGroup / SuperGroup, Experts % SuperGroup, Wave]>(
                        g_offs,
                    )
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

            let run_gu_wg =
                |device: &mut Device,
                 gu_codes: &GuCodesDm<Hidden, Intermediate, Chips, BothClusters>,
                 batch_x_f8: &BatchXF8GrpDm<
                    Experts,
                    Hidden,
                    Intermediate,
                    Wave,
                    Chips,
                    WaveCluster,
                >|
                 -> GuOutRawWgDm<Hidden, Intermediate, Wave, Chips, WaveCluster> {
                    // SAFETY: Both clusters hold identical weights for the active expert.
                    let gu_wc: DmTensorView<
                        '_,
                        f8e4m3,
                        Chips,
                        WaveCluster,
                        GuSlices<Hidden, Intermediate>,
                        m![
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ],
                    > = unsafe { gu_codes.view().reshape() };
                    // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                    let bx_wg: DmTensorView<
                        '_,
                        f8e4m3,
                        Chips,
                        WaveCluster,
                        GuSlices<Hidden, Intermediate>,
                        m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }, Hidden % 32],
                    > = unsafe { batch_x_f8.view().reshape() };
                    let mut out: GuOutRawWgDm<Hidden, Intermediate, Wave, Chips, WaveCluster> =
                        DmTensor::new();
                    for step in 0..WgSteps::<Intermediate, Wave>::SIZE {
                        let bx_v = bx_wg
                            .clone()
                            .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                                { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                                { Wgb<Intermediate, Wave> },
                                Hidden % 32
                            ]>(step)
                            .unpad::<m![{ Wgb<Intermediate, Wave> }, Hidden % 32]>();
                        let x_trf = load_x_f8_trf::<
                            Hidden,
                            Intermediate,
                            WgBatch<Intermediate, Wave>,
                            Chips,
                            WaveCluster,
                        >(device, bx_v);
                        let out_v = out
                            .view_mut()
                            .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                                { Wgs<Intermediate, Wave> } = 1 #{!} ({ Wgs<Intermediate, Wave> }),
                                Term,
                                Intermediate % 16 / 8,
                                ({ Wgb<Intermediate, Wave> }) / 8,
                                Intermediate % 8,
                                ({ Wgb<Intermediate, Wave> }) % 8
                            ]>(step);
                        contract_gu_raw_main::<
                            Hidden,
                            Intermediate,
                            WgBatch<Intermediate, Wave>,
                            Chips,
                            WaveCluster,
                            _,
                        >(device, gu_wc.clone(), &x_trf, out_v);
                    }
                    out
                };

            let run_swiglu_scaled_wg = |device: &mut Device,
                                        gu_out: &GuOutRawWgDm<
                Hidden,
                Intermediate,
                Wave,
                Chips,
                WaveCluster,
            >,
                                        x_scales: &XScaleKeptGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                WaveCluster,
            >,
                                        s_vrf: &GuScaleVrf<
                Hidden,
                Intermediate,
                Chips,
                WaveCluster,
            >|
             -> MidGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                WaveCluster,
            > {
                // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                let xs_wg: DmTensorView<
                    '_,
                    f32,
                    Chips,
                    WaveCluster,
                    GuKept<Hidden, Intermediate>,
                    m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }],
                > = unsafe { x_scales.view().reshape() };
                let act_vrf: VrfTensor<
                    f32,
                    Chips,
                    WaveCluster,
                    GuKept<Hidden, Intermediate>,
                    m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) / 8,
                        ({ Wgb<Intermediate, Wave> }) % 8
                    ],
                > = device
                    .sub
                    .begin(xs_wg)
                    .fetch::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) / 8
                    ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .collect::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) / 8
                    ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .to_vrf();
                let scaled: GuOutRawWgDm<Hidden, Intermediate, Wave, Chips, WaveCluster> = device
                    .main
                    .begin(gu_out.view())
                    .fetch::<m![
                        { Wgs<Intermediate, Wave> },
                        Term,
                        Intermediate % 16 / 8,
                        ({ Wgb<Intermediate, Wave> }) / 8,
                        Intermediate % 8
                    ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .collect::<m![
                        { Wgs<Intermediate, Wave> },
                        Term,
                        Intermediate % 16 / 8,
                        ({ Wgb<Intermediate, Wave> }) / 8,
                        Intermediate % 8
                    ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Wgs<Intermediate, Wave> },
                        Term,
                        Intermediate % 16 / 8,
                        ({ Wgb<Intermediate, Wave> }) / 8,
                        Intermediate % 8,
                        ({ Wgb<Intermediate, Wave> }) % 8 / 4
                    ], m![({ Wgb<Intermediate, Wave> }) % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), s_vrf)
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &act_vrf)
                    .vector_widen_concat::<m![
                        { Wgs<Intermediate, Wave> },
                        Term,
                        Intermediate % 16 / 8,
                        ({ Wgb<Intermediate, Wave> }) / 8,
                        Intermediate % 8
                    ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .vector_final()
                    .commit_trim::<m![({ Wgb<Intermediate, Wave> }) % 8]>()
                    .commit();
                let mut out_wg: DmTensor<
                    bf16,
                    Chips,
                    WaveCluster,
                    GuKept<Hidden, Intermediate>,
                    m![
                        { Wgs<Intermediate, Wave> },
                        { Wgb<Intermediate, Wave> },
                        Intermediate % 16
                    ],
                > = DmTensor::new();
                for step in 0..WgSteps::<Intermediate, Wave>::SIZE {
                    let up_vrf: VrfTensor<
                        f32,
                        Chips,
                        WaveCluster,
                        GuKept<Hidden, Intermediate>,
                        m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8,
                            ({ Wgb<Intermediate, Wave> }) % 8
                        ],
                    > = device
                        .sub
                        .begin(
                            scaled
                                .view()
                                .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                                    { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                                    Term,
                                    Intermediate % 16 / 8,
                                    ({ Wgb<Intermediate, Wave> }) / 8,
                                    Intermediate % 8,
                                    ({ Wgb<Intermediate, Wave> }) % 8
                                ]>(step)
                                .tile::<m![Term], 1, m![
                                    { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                                    Term = 1 # 2,
                                    Intermediate % 16 / 8,
                                    ({ Wgb<Intermediate, Wave> }) / 8,
                                    Intermediate % 8,
                                    ({ Wgb<Intermediate, Wave> }) % 8
                                ]>(1),
                        )
                        .fetch::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8
                        ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                        .collect::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8
                        ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                        .to_vrf();
                    let mid_sums = device
                        .main
                        .begin(
                            scaled
                                .view()
                                .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                                    { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                                    Term,
                                    Intermediate % 16 / 8,
                                    ({ Wgb<Intermediate, Wave> }) / 8,
                                    Intermediate % 8,
                                    ({ Wgb<Intermediate, Wave> }) % 8
                                ]>(step)
                                .tile::<m![Term], 1, m![
                                    { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                                    Term = 1 # 2,
                                    Intermediate % 16 / 8,
                                    ({ Wgb<Intermediate, Wave> }) / 8,
                                    Intermediate % 8,
                                    ({ Wgb<Intermediate, Wave> }) % 8
                                ]>(0),
                        )
                        .fetch::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8
                        ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                        .collect::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8
                        ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8,
                            ({ Wgb<Intermediate, Wave> }) % 8 / 4
                        ], m![({ Wgb<Intermediate, Wave> }) % 4]>()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8
                        ], m![({ Wgb<Intermediate, Wave> }) % 8]>()
                        .vector_final();
                    let out_v = out_wg
                        .view_mut()
                        .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                            { Wgs<Intermediate, Wave> } = 1 #{!} ({ Wgs<Intermediate, Wave> }),
                            { Wgb<Intermediate, Wave> },
                            Intermediate % 16
                        ]>(step);
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![({ Wgb<Intermediate, Wave> }) % 8],
                        m![
                            Intermediate % 16 / 8,
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            Intermediate % 8 / 4,
                            ({ Wgb<Intermediate, Wave> }) % 8
                        ],
                        m![Intermediate % 4],
                        _,
                        _,
                    >(mid_sums, out_v);
                }
                // SAFETY: `(WgSteps, WgBatch) == (Experts % SuperGroup, Wave)`.
                unsafe { out_wg.reshape() }
            };

            let run_down_wg = |device: &mut Device,
                               down_codes: &DownCodesDm<
                Hidden,
                Intermediate,
                Chips,
                BothClusters,
            >,
                               mid_local: &MidLocalGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
                WaveCluster,
            >,
                               down_scale_vrf: &DownScaleVrf<
                Hidden,
                Intermediate,
                WgBatch<Intermediate, Wave>,
                Chips,
                WaveCluster,
            >|
             -> WgDownOutDm<Hidden, Intermediate, Wave, Chips> {
                // SAFETY: Both clusters hold identical weights for the active expert.
                let down_wc: DmTensorView<
                    '_,
                    f8e4m3,
                    Chips,
                    WaveCluster,
                    DownSlices<Hidden, Intermediate>,
                    m![
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % 16 / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ],
                > = unsafe { down_codes.view().reshape() };
                // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                let mid_wg: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    WaveCluster,
                    DownSlices<Hidden, Intermediate>,
                    m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }, Intermediate % 16],
                > = unsafe { mid_local.view().reshape() };
                let mut out: WgDownOutDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
                for step in 0..WgSteps::<Intermediate, Wave>::SIZE {
                    let ml_v = mid_wg
                        .clone()
                        .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                            { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                            { Wgb<Intermediate, Wave> },
                            Intermediate % 16
                        ]>(step)
                        .unpad::<m![{ Wgb<Intermediate, Wave> }, Intermediate % 16]>();
                    let mid_trf = load_mid_trf::<
                        Hidden,
                        Intermediate,
                        WgBatch<Intermediate, Wave>,
                        Chips,
                        WaveCluster,
                    >(device, ml_v);
                    let out_v = out
                        .view_mut()
                        .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                            { Wgs<Intermediate, Wave> } = 1 #{!} ({ Wgs<Intermediate, Wave> }),
                            ({ Wgb<Intermediate, Wave> }) % 8,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(step);
                    contract_down_scaled_main::<
                        Hidden,
                        Intermediate,
                        WgBatch<Intermediate, Wave>,
                        Chips,
                        WaveCluster,
                        _,
                    >(device, down_wc.clone(), &mid_trf, down_scale_vrf, out_v);
                }
                out
            };

            let scatter_wg =
                |device: &mut Device,
                 slot_out: &mut HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
                 s_offs: &HbmTensor<
                    i32,
                    Chips,
                    m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
                >,
                 down_dm: WgDownOutDm<Hidden, Intermediate, Wave, Chips>| {
                    // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                    let s_v: HbmTensorView<
                        '_,
                        i32,
                        Chips,
                        m![
                            PairGroup / SuperGroup,
                            { Wgs<Intermediate, Wave> },
                            { Wgb<Intermediate, Wave> }
                        ],
                    > = unsafe { s_offs.view().reshape() };
                    slot_out
                        .view_mut()
                        .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                        .by_byte_offsets::<m![
                            PairGroup / SuperGroup,
                            { Wgs<Intermediate, Wave> },
                            { Wgb<Intermediate, Wave> }
                        ]>(s_v)
                        .from_dm(&mut device.tdma, down_dm);
                };

            for idx in 0..num_work {
                let e = work_experts
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts]>(idx)
                    .to_spm(&mut device.tdma) as usize;
                let waves_e_val = waves_hbm
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(e)
                    .to_spm(&mut device.tdma) as usize;

                let rem_waves = waves_e_val - wave_start;
                let wg_waves = const {
                    if MaxWaves::<Rows, Wave>::SIZE >= PairGroup::SIZE
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(PairGroup::SIZE)
                    {
                        PairGroup::SIZE
                    } else if Wave::SIZE == 8
                        && MaxWaves::<Rows, Wave>::SIZE >= 4
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(4)
                    {
                        4
                    } else {
                        PairGroup::SIZE
                    }
                };
                let full_grps = if const {
                    (MaxWaves::<Rows, Wave>::SIZE >= PairGroup::SIZE
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(PairGroup::SIZE))
                        || (Wave::SIZE == 8
                            && MaxWaves::<Rows, Wave>::SIZE >= 4
                            && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(4))
                } {
                    rem_waves / wg_waves
                } else {
                    0
                };
                if const {
                    MaxWaves::<Rows, Wave>::SIZE >= PairGroup::SIZE
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(PairGroup::SIZE)
                } {
                    if full_grps > 0 {
                        gu_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / ({ Gb<Hidden, Intermediate> }),
                                Hidden / 32,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ]>(e)
                            .to_dm_view(&mut device.tdma, gu_buf.view_mut());

                        down_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Intermediate / 16,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ]>(e)
                            .to_dm_view(&mut device.tdma, down_buf.view_mut());

                        let gu_scale_e_raw: DmTensor<
                            f32,
                            Chips,
                            BothClusters,
                            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                            m![Term, Intermediate % 16],
                        > = gu_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / 16,
                                Term,
                                Intermediate % 16
                            ]>(e)
                            .to_dm(&mut device.tdma);
                        // SAFETY: Both clusters hold identical expert scales and `I / 16 == GuKept`.
                        let gu_scale_e_dm: DmTensor<
                            f32,
                            Chips,
                            WaveCluster,
                            GuKept<Hidden, Intermediate>,
                            m![Term, Intermediate % 16],
                        > = unsafe { gu_scale_e_raw.reshape() };
                        let gu_scale_e_vrf: GuScaleVrf<Hidden, Intermediate, Chips, WaveCluster> =
                            device
                                .sub
                                .begin(gu_scale_e_dm.view())
                                .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                                .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                                .to_vrf();

                        let down_scale_e_raw: DmTensor<
                            f32,
                            Chips,
                            BothClusters,
                            m![
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                ({ Wgb<Intermediate, Wave> }) / 8,
                                1 # ({ Di<Intermediate, WgBatch<Intermediate, Wave>> })
                            ],
                            m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                        > = down_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>(e)
                            .to_dm(&mut device.tdma);
                        // SAFETY: Both clusters hold identical expert scales.
                        let down_scale_e_dm: DmTensor<
                            f32,
                            Chips,
                            WaveCluster,
                            DownOutSlices<Hidden, Intermediate, WgBatch<Intermediate, Wave>>,
                            m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                        > = unsafe { down_scale_e_raw.reshape() };
                        let down_scale_e_vrf: DownScaleVrf<
                    Hidden,
                    Intermediate,
                    WgBatch<Intermediate, Wave>,
                    Chips,
                    WaveCluster,
                > = device
                    .sub
                    .begin(down_scale_e_dm.view())
                    .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![Hidden % 8]>()
                    .to_vrf();
                        let stage_g_wg = |device: &mut Device,
                                          wg: usize,
                                          dst: &mut HbmTensor<
                            i32,
                            Chips,
                            m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
                        >| {
                            // SAFETY: `PairGroup == 16 == (PairGroup / SuperGroup) * SuperGroup`.
                            let dst_flat = unsafe {
                                dst.view_mut().reshape::<Chips, m![
                                    { Mw<Rows, Wave> } = ({ Cl<16> }),
                                    Wave
                                ]>()
                            };
                            gather_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> },
                                    Wave
                                ]>(e)
                                .tile::<m![{ Mw<Rows, Wave> }], 16, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> } = ({ Cl<16> }) # ({ Mw<Rows, Wave> }),
                                    Wave
                                ]>(wg * PairGroup::SIZE)
                                .to_hbm_view(&mut device.tdma, dst_flat);
                        };
                        let stage_s_wg = |device: &mut Device,
                                          wg: usize,
                                          dst: &mut HbmTensor<
                            i32,
                            Chips,
                            m![PairGroup / SuperGroup, Experts % SuperGroup, Wave],
                        >| {
                            // SAFETY: `PairGroup == 16 == (PairGroup / SuperGroup) * SuperGroup`.
                            let dst_flat = unsafe {
                                dst.view_mut().reshape::<Chips, m![
                                    { Mw<Rows, Wave> } = ({ Cl<16> }),
                                    Wave
                                ]>()
                            };
                            scatter_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> },
                                    Wave
                                ]>(e)
                                .tile::<m![{ Mw<Rows, Wave> }], 16, m![
                                    Experts = 1 # Experts,
                                    { Mw<Rows, Wave> } = ({ Cl<16> }) # ({ Mw<Rows, Wave> }),
                                    Wave
                                ]>(wg * PairGroup::SIZE)
                                .to_hbm_view(&mut device.tdma, dst_flat);
                        };
                        let mut xf8_a: BatchXF8GrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();
                        let mut xs_a: XScaleKeptGrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();
                        let mut xf8_b: BatchXF8GrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();
                        let mut xs_b: XScaleKeptGrpDm<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();

                        let wg1 = if full_grps > 1 { 1 } else { 0 };
                        stage_g_wg(device, 0, &mut g_a);
                        gather_wg(device, &g_a, &mut x_a);
                        stage_s_wg(device, 0, &mut s_a);
                        stage_g_wg(device, wg1, &mut g_b);
                        gather_wg(device, &g_b, &mut x_b);

                        quantize_x_grp_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        >(device, &x_a, &mut xf8_a, &mut xs_a);
                        let gu_out_0 = run_gu_wg(device, &gu_buf, &xf8_a);
                        let mid_0 = run_swiglu_scaled_wg(device, &gu_out_0, &xs_a, &gu_scale_e_vrf);
                        let mid_r_0 = spread_mid_grp_cl::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        >(device, &mid_0);
                        quantize_x_grp_into::<
                            Experts,
                            Hidden,
                            Intermediate,
                            Wave,
                            Chips,
                            WaveCluster,
                        >(device, &x_b, &mut xf8_b, &mut xs_b);
                        let dm_0 = run_down_wg(device, &down_buf, &mid_r_0, &down_scale_e_vrf);
                        scatter_wg(device, &mut slot_out, &s_a, dm_0);

                        if full_grps > 1 {
                            let pairs = (full_grps - 1) / 2;
                            let max_pairs = MaxWaves::<Rows, Wave>::SIZE / PairGroup::SIZE / 2;
                            for half in 0..max_pairs {
                                if half < pairs {
                                    let wg_b = 2 * half + 1;
                                    let wg_a_next = 2 * half + 2;
                                    let wg_b_next = 2 * half + 3;
                                    let wg_b_idx = if wg_b_next < full_grps {
                                        wg_b_next
                                    } else {
                                        full_grps - 1
                                    };

                                    stage_g_wg(device, wg_a_next, &mut g_a);
                                    gather_wg(device, &g_a, &mut x_a);
                                    stage_s_wg(device, wg_b, &mut s_b);
                                    let gu_out_b = run_gu_wg(device, &gu_buf, &xf8_b);
                                    let mid_b = run_swiglu_scaled_wg(
                                        device,
                                        &gu_out_b,
                                        &xs_b,
                                        &gu_scale_e_vrf,
                                    );
                                    let mid_r_b =
                                        spread_mid_grp_cl::<
                                            Experts,
                                            Hidden,
                                            Intermediate,
                                            Wave,
                                            Chips,
                                            WaveCluster,
                                        >(device, &mid_b);
                                    quantize_x_grp_into::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        WaveCluster,
                                    >(
                                        device, &x_a, &mut xf8_a, &mut xs_a
                                    );
                                    let dm_b =
                                        run_down_wg(device, &down_buf, &mid_r_b, &down_scale_e_vrf);
                                    scatter_wg(device, &mut slot_out, &s_b, dm_b);

                                    stage_g_wg(device, wg_b_idx, &mut g_b);
                                    gather_wg(device, &g_b, &mut x_b);
                                    stage_s_wg(device, wg_a_next, &mut s_a);
                                    let gu_out_a = run_gu_wg(device, &gu_buf, &xf8_a);
                                    let mid_a = run_swiglu_scaled_wg(
                                        device,
                                        &gu_out_a,
                                        &xs_a,
                                        &gu_scale_e_vrf,
                                    );
                                    let mid_r_a =
                                        spread_mid_grp_cl::<
                                            Experts,
                                            Hidden,
                                            Intermediate,
                                            Wave,
                                            Chips,
                                            WaveCluster,
                                        >(device, &mid_a);
                                    quantize_x_grp_into::<
                                        Experts,
                                        Hidden,
                                        Intermediate,
                                        Wave,
                                        Chips,
                                        WaveCluster,
                                    >(
                                        device, &x_b, &mut xf8_b, &mut xs_b
                                    );
                                    let dm_a =
                                        run_down_wg(device, &down_buf, &mid_r_a, &down_scale_e_vrf);
                                    scatter_wg(device, &mut slot_out, &s_a, dm_a);
                                }
                            }

                            if full_grps % 2 == 0 {
                                let last_wg = full_grps - 1;
                                stage_s_wg(device, last_wg, &mut s_b);
                                let gu_out_l = run_gu_wg(device, &gu_buf, &xf8_b);
                                let mid_l =
                                    run_swiglu_scaled_wg(device, &gu_out_l, &xs_b, &gu_scale_e_vrf);
                                let mid_r_l = spread_mid_grp_cl::<
                                    Experts,
                                    Hidden,
                                    Intermediate,
                                    Wave,
                                    Chips,
                                    WaveCluster,
                                >(device, &mid_l);
                                let dm_last =
                                    run_down_wg(device, &down_buf, &mid_r_l, &down_scale_e_vrf);
                                scatter_wg(device, &mut slot_out, &s_b, dm_last);
                            }
                        }
                    }
                } else if const {
                    Wave::SIZE == 8
                        && MaxWaves::<Rows, Wave>::SIZE >= 4
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(4)
                } {
                    if full_grps > 0 {
                        #[derive(Clone, Debug)]
                        struct SmallWgBatch<W>(PhantomData<W>);
                        impl<W: AxisName> AxisName for SmallWgBatch<W> {
                            const NAME: Ident = Ident::new("SmallWgBatch");
                            const SIZE: usize = 2 * W::SIZE;
                        }
                        type SmallBatch<W> = SmallWgBatch<W>;
                        type Sb<W> = Symbol<SmallWgBatch<W>>;
                        type GuQuantSmall<H, I, W> = Quantization<
                            m![{ Sb<W> }, H % 32 / 8],
                            m![{ Sb<W> }, H % 32 / 4],
                            H,
                            m![{ Sb<W> }],
                            GuScaleCopySlices<H, I>,
                            m![{ Sb<W> } / 8],
                            m![{ Sb<W> } % 8],
                        >;

                        gu_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / ({ Gb<Hidden, Intermediate> }),
                                Hidden / 32,
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ]>(e)
                            .to_dm_view(&mut device.tdma, gu_buf.view_mut());

                        down_codes_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Intermediate / 16,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ]>(e)
                            .to_dm_view(&mut device.tdma, down_buf.view_mut());

                        let gu_scale_e_raw: DmTensor<
                            f32,
                            Chips,
                            BothClusters,
                            m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                            m![Term, Intermediate % 16],
                        > = gu_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Intermediate / 16,
                                Term,
                                Intermediate % 16
                            ]>(e)
                            .to_dm(&mut device.tdma);
                        // SAFETY: Both clusters hold identical expert scales and `I / 16 == GuKept`.
                        let gu_scale_e_dm: DmTensor<
                            f32,
                            Chips,
                            WaveCluster,
                            GuKept<Hidden, Intermediate>,
                            m![Term, Intermediate % 16],
                        > = unsafe { gu_scale_e_raw.reshape() };
                        let gu_scale_e_vrf: GuScaleVrf<Hidden, Intermediate, Chips, WaveCluster> =
                            device
                                .sub
                                .begin(gu_scale_e_dm.view())
                                .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                                .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                                .to_vrf();

                        let down_scale_e_raw: DmTensor<
                            f32,
                            Chips,
                            BothClusters,
                            m![
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                ({ Sb<Wave> }) / 8,
                                1 # ({ Di<Intermediate, SmallBatch<Wave>> })
                            ],
                            m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                        > = down_scales_all
                            .view()
                            .tile::<m![Experts], 1, m![
                                Experts = 1 # Experts,
                                Hidden / ({ Dhb<Hidden, Intermediate> }),
                                Hidden % ({ Dhb<Hidden, Intermediate> })
                            ]>(e)
                            .to_dm(&mut device.tdma);
                        // SAFETY: Both clusters hold identical expert scales.
                        let down_scale_e_dm: DmTensor<
                            f32,
                            Chips,
                            WaveCluster,
                            DownOutSlices<Hidden, Intermediate, SmallBatch<Wave>>,
                            m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                        > = unsafe { down_scale_e_raw.reshape() };
                        let down_scale_e_vrf: DownScaleVrf<
                            Hidden,
                            Intermediate,
                            SmallBatch<Wave>,
                            Chips,
                            WaveCluster,
                        > = device
                            .sub
                            .begin(down_scale_e_dm.view())
                            .fetch::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                                Hidden % 8
                            ]>()
                            .collect::<m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8], m![
                                Hidden % 8
                            ]>()
                            .to_vrf();

                        // SAFETY: Both clusters hold identical weights for the active expert.
                        let gu_wc: DmTensorView<
                            '_,
                            f8e4m3,
                            Chips,
                            WaveCluster,
                            GuSlices<Hidden, Intermediate>,
                            m![
                                Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                                Term,
                                Intermediate % 16 / 8,
                                Hidden % 32 / 8,
                                Intermediate % 8,
                                Hidden % 8
                            ],
                        > = unsafe { gu_buf.view().reshape() };
                        // SAFETY: Both clusters hold identical weights for the active expert.
                        let down_wc: DmTensorView<
                            '_,
                            f8e4m3,
                            Chips,
                            WaveCluster,
                            DownSlices<Hidden, Intermediate>,
                            m![
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Intermediate % 16 / 4,
                                Hidden % 8,
                                Intermediate % 4
                            ],
                        > = unsafe { down_buf.view().reshape() };

                        let mut g_s4 =
                            HbmTensor::<i32, Chips, m![PairGroup / SuperGroup, { Sb<Wave> }]>::new(
                            );
                        let mut s_s4 =
                            HbmTensor::<i32, Chips, m![PairGroup / SuperGroup, { Sb<Wave> }]>::new(
                            );
                        let mut x_s4: BatchXDm<Hidden, SmallBatch<Wave>, Chips, WaveCluster> =
                            DmTensor::new();
                        let mut gu_out_s4: GuOutDm<
                            Hidden,
                            Intermediate,
                            SmallBatch<Wave>,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();
                        let mut down_out_s4: DownOutDm<
                            Hidden,
                            Intermediate,
                            SmallBatch<Wave>,
                            Chips,
                            WaveCluster,
                        > = DmTensor::new();

                        for wg in 0..MaxWaves::<Rows, Wave>::SIZE / 4 {
                            if wg < full_grps {
                                // SAFETY: `4 * Wave == (PairGroup / SuperGroup) * SmallWgBatch<Wave>`.
                                let g_dst = unsafe {
                                    g_s4.view_mut()
                                        .reshape::<Chips, m![{ Mw<Rows, Wave> } = ({ Cl<4> }), Wave]>()
                                };
                                gather_all
                                    .view()
                                    .tile::<m![Experts], 1, m![
                                        Experts = 1 # Experts,
                                        { Mw<Rows, Wave> },
                                        Wave
                                    ]>(e)
                                    .tile::<m![{ Mw<Rows, Wave> }], 4, m![
                                        Experts = 1 # Experts,
                                        { Mw<Rows, Wave> } = ({ Cl<4> }) # ({ Mw<Rows, Wave> }),
                                        Wave
                                    ]>(wg * 4)
                                    .to_hbm_view(&mut device.tdma, g_dst);
                                // SAFETY: `4 * Wave == (PairGroup / SuperGroup) * SmallWgBatch<Wave>`.
                                let s_dst = unsafe {
                                    s_s4.view_mut()
                                        .reshape::<Chips, m![{ Mw<Rows, Wave> } = ({ Cl<4> }), Wave]>()
                                };
                                scatter_all
                                    .view()
                                    .tile::<m![Experts], 1, m![
                                        Experts = 1 # Experts,
                                        { Mw<Rows, Wave> },
                                        Wave
                                    ]>(e)
                                    .tile::<m![{ Mw<Rows, Wave> }], 4, m![
                                        Experts = 1 # Experts,
                                        { Mw<Rows, Wave> } = ({ Cl<4> }) # ({ Mw<Rows, Wave> }),
                                        Wave
                                    ]>(wg * 4)
                                    .to_hbm_view(&mut device.tdma, s_dst);

                                x.view()
                                    .gather::<m![Rows], m![Hidden]>()
                                    .by_byte_offsets::<m![PairGroup / SuperGroup, { Sb<Wave> }]>(
                                        &g_s4,
                                    )
                                    .to_dm_view(&mut device.tdma, x_s4.view_mut());

                                // SAFETY: Each `I / Gb` block replica holds identical gathered rows.
                                let bx_s4: DmTensorView<
                                    '_,
                                    bf16,
                                    Chips,
                                    WaveCluster,
                                    GuSlices<Hidden, Intermediate>,
                                    m![{ Sb<Wave> }, Hidden % 32],
                                > = unsafe { x_s4.view().reshape() };
                                let mut xs_rep: DmTensor<
                                    f32,
                                    Chips,
                                    WaveCluster,
                                    GuScaleCopySlices<Hidden, Intermediate>,
                                    m![{ Sb<Wave> } / 8, { Sb<Wave> } % 8 / 2, { Sb<Wave> } % 2],
                                > = DmTensor::new();
                                GuQuantSmall::<Hidden, Intermediate, Wave>::scales_f32(
                                    &mut device.main,
                                    bx_s4.clone(),
                                )
                                .commit_view(xs_rep.view_mut());
                                // SAFETY: Every `GuCopyParts` slice holds the identical reduced per-row scale.
                                let xs_s: DmTensorView<
                                    '_,
                                    f32,
                                    Chips,
                                    WaveCluster,
                                    GuSlices<Hidden, Intermediate>,
                                    m![{ Sb<Wave> }],
                                > = unsafe { xs_rep.view().reshape() };
                                let x_fac: VrfTensor<
                                    f32,
                                    Chips,
                                    WaveCluster,
                                    GuSlices<Hidden, Intermediate>,
                                    m![{ Sb<Wave> } / 8, { Sb<Wave> } % 8],
                                > = device
                                    .sub
                                    .begin(xs_s)
                                    .fetch::<m![{ Sb<Wave> } / 8], m![{ Sb<Wave> } % 8]>()
                                    .collect::<m![{ Sb<Wave> } / 8], m![{ Sb<Wave> } % 8]>()
                                    .to_vrf();
                                let mut x_f8: BatchXF8Dm<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                > = DmTensor::new();
                                GuQuantSmall::<Hidden, Intermediate, Wave>::rows(
                                    &mut device.main,
                                    bx_s4,
                                    &x_fac,
                                )
                                .commit_view(x_f8.view_mut());
                                // SAFETY: `(Sb / 8, 8 / 2, 2) == Sb`.
                                let xs_flat: DmTensorView<
                                    '_,
                                    f32,
                                    Chips,
                                    WaveCluster,
                                    GuScaleCopySlices<Hidden, Intermediate>,
                                    m![{ Sb<Wave> }],
                                > = unsafe { xs_rep.view().reshape() };
                                let mut xs_kept: XScaleKeptDm<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                > = DmTensor::new();
                                xs_flat
                                    .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                                        Intermediate / ({ Gb<Hidden, Intermediate> }),
                                        { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
                                    ]>(0)
                                    .to_dm_view(&mut device.tdma, xs_kept.view_mut());
                                let x_trf = load_x_f8_trf::<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                >(device, x_f8.view());
                                let a_vrf =
                                    load_gu_act_scale_vrf::<
                                        Hidden,
                                        Intermediate,
                                        SmallBatch<Wave>,
                                        Chips,
                                        WaveCluster,
                                    >(device, xs_kept.view());
                                contract_gu_main::<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                    _,
                                >(
                                    device,
                                    gu_wc.clone(),
                                    &x_trf,
                                    &gu_scale_e_vrf,
                                    &a_vrf,
                                    gu_out_s4.view_mut(),
                                );

                                let up_vrf: VrfTensor<
                                    f32,
                                    Chips,
                                    WaveCluster,
                                    GuKept<Hidden, Intermediate>,
                                    m![{ Sb<Wave> }, Intermediate % 16 / 8, Intermediate % 8],
                                > = device
                                    .sub
                                    .begin(gu_out_s4.view().tile::<m![Term], 1, m![
                                        Term = 1 # 2,
                                        { Sb<Wave> },
                                        Intermediate % 16
                                    ]>(1))
                                    .fetch::<m![{ Sb<Wave> }], m![Intermediate % 16]>()
                                    .fetch_cast::<f32>()
                                    .collect::<m![{ Sb<Wave> }, Intermediate % 16 / 8], m![
                                        Intermediate % 8
                                    ]>()
                                    .to_vrf();
                                let mid_kept: MidDm<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                > = device
                                    .main
                                    .begin(gu_out_s4.view().tile::<m![Term], 1, m![
                                        Term = 1 # 2,
                                        { Sb<Wave> },
                                        Intermediate % 16
                                    ]>(0))
                                    .fetch::<m![{ Sb<Wave> }], m![Intermediate % 16]>()
                                    .fetch_cast::<f32>()
                                    .collect::<m![{ Sb<Wave> }, Intermediate % 16 / 8], m![
                                        Intermediate % 8
                                    ]>()
                                    .vector_init()
                                    .vector_intra_slice_tag(TagMode::Zero)
                                    .vector_narrow_split::<m![
                                        { Sb<Wave> },
                                        Intermediate % 16 / 4
                                    ], m![Intermediate % 4]>()
                                    .vector_silu()
                                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                                    .vector_widen_concat::<m![
                                        { Sb<Wave> },
                                        Intermediate % 16 / 8
                                    ], m![Intermediate % 8]>()
                                    .vector_final()
                                    .cast::<bf16, m![Intermediate % 8 # 16]>()
                                    .commit_trim::<m![Intermediate % 8]>()
                                    .commit();

                                // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
                                let mid_cl: DmTensorView<
                                    '_,
                                    bf16,
                                    Chips,
                                    WaveCluster,
                                    m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                                    m![{ Sb<Wave> }, Intermediate % 16],
                                > = unsafe { mid_kept.view().reshape() };
                                let mut mid_local_raw: DmTensor<
                                    bf16,
                                    Chips,
                                    WaveCluster,
                                    m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
                                    m![{ Sb<Wave> }, Intermediate % 16],
                                > = DmTensor::new();
                                mid_cl.to_dm_view(&mut device.tdma, mid_local_raw.view_mut());
                                // SAFETY: `256 / Di16 == DownHParts`, matching `DownSlices`.
                                let mid_local: MidLocalDm<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                > = unsafe { mid_local_raw.reshape() };

                                let mid_trf =
                                    load_mid_trf::<
                                        Hidden,
                                        Intermediate,
                                        SmallBatch<Wave>,
                                        Chips,
                                        WaveCluster,
                                    >(device, mid_local.view());
                                contract_down_scaled_main::<
                                    Hidden,
                                    Intermediate,
                                    SmallBatch<Wave>,
                                    Chips,
                                    WaveCluster,
                                    _,
                                >(
                                    device,
                                    down_wc.clone(),
                                    &mid_trf,
                                    &down_scale_e_vrf,
                                    down_out_s4.view_mut(),
                                );

                                slot_out
                                    .view_mut()
                                    .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                                    .by_byte_offsets::<m![PairGroup / SuperGroup, { Sb<Wave> }]>(
                                        s_s4.view(),
                                    )
                                    .from_dm_view(&mut device.tdma, down_out_s4.view());
                            }
                        }
                    }
                }

                let tail_start = full_grps * wg_waves;
                let tail_waves = rem_waves - tail_start;
                if tail_waves > 0 {
                    let mut gu_tail: GuCodesDm<Hidden, Intermediate, Chips, Cluster> =
                        DmTensor::new();
                    let mut down_tail: DownCodesDm<Hidden, Intermediate, Chips, Cluster> =
                        DmTensor::new();
                    gu_codes_all
                        .view()
                        .tile::<m![Experts], 1, m![
                            Experts = 1 # Experts,
                            Intermediate / ({ Gb<Hidden, Intermediate> }),
                            Hidden / 32,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>(e)
                        .to_dm_view(&mut device.tdma, gu_tail.view_mut());
                    down_codes_all
                        .view()
                        .tile::<m![Experts], 1, m![
                            Experts = 1 # Experts,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate / 16,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>(e)
                        .to_dm_view(&mut device.tdma, down_tail.view_mut());
                    let gu_scale_tail_raw: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                        m![Term, Intermediate % 16],
                    > = gu_scales_all
                        .view()
                        .tile::<m![Experts], 1, m![
                            Experts = 1 # Experts,
                            Intermediate / 16,
                            Term,
                            Intermediate % 16
                        ]>(e)
                        .to_dm(&mut device.tdma);
                    // SAFETY: `I / 16 == (I / Gb, I % Gb / 16)`.
                    let gu_scale_tail_dm: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        GuKept<Hidden, Intermediate>,
                        m![Term, Intermediate % 16],
                    > = unsafe { gu_scale_tail_raw.reshape() };
                    let s_vrf: GuScaleVrf<Hidden, Intermediate, Chips, Cluster> = device
                        .sub
                        .begin(gu_scale_tail_dm.view())
                        .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .to_vrf();
                    let down_scale_tail_dm: DmTensor<
                        f32,
                        Chips,
                        Cluster,
                        DownOutSlices<Hidden, Intermediate, Wave>,
                        m![Hidden % ({ Dhb<Hidden, Intermediate> })],
                    > = down_scales_all
                        .view()
                        .tile::<m![Experts], 1, m![
                            Experts = 1 # Experts,
                            Hidden / ({ Dhb<Hidden, Intermediate> }),
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(e)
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

                    for tw in 0..wg_waves {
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
                                m![W, H % 32 / 8],
                                m![W, H % 32 / 4],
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
                                m![Wave, Hidden % 32],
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
                                .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                                    Intermediate / ({ Gb<Hidden, Intermediate> }),
                                    { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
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

                            let up_vrf: VrfTensor<
                                f32,
                                Chips,
                                Cluster,
                                GuKept<Hidden, Intermediate>,
                                m![Wave, Intermediate % 16 / 8, Intermediate % 8],
                            > = device
                                .sub
                                .begin(gu_out_buf.view().tile::<m![Term], 1, m![
                                    Term = 1 # 2,
                                    Wave,
                                    Intermediate % 16
                                ]>(1))
                                .fetch::<m![Wave], m![Intermediate % 16]>()
                                .fetch_cast::<f32>()
                                .collect::<m![Wave, Intermediate % 16 / 8], m![Intermediate % 8]>()
                                .to_vrf();
                            let mid_kept: MidDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                                device
                                    .main
                                    .begin(gu_out_buf.view().tile::<m![Term], 1, m![
                                        Term = 1 # 2,
                                        Wave,
                                        Intermediate % 16
                                    ]>(0))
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
                                    .commit();

                            // SAFETY: `GuKept` and `m![I / 16, 1 # Gp]` name the exact same slices.
                            let mid_cl: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                Cluster,
                                m![Intermediate / 16, 1 # ({ Gp<Intermediate> })],
                                m![Wave, Intermediate % 16],
                            > = unsafe { mid_kept.view().reshape() };
                            let mut mid_local_raw: DmTensor<
                                bf16,
                                Chips,
                                Cluster,
                                m![256 / ({ Di16<Intermediate> }), Intermediate / 16],
                                m![Wave, Intermediate % 16],
                            > = DmTensor::new();
                            mid_cl.to_dm_view(&mut device.tdma, mid_local_raw.view_mut());
                            // SAFETY: `256 / Di16 == DownHParts`, matching `DownSlices`.
                            let mid_local: MidLocalDm<Hidden, Intermediate, Wave, Chips, Cluster> =
                                unsafe { mid_local_raw.reshape() };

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
    }

    slot_out
}

fn build_keys_packed<Rows: AxisName, Experts: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    indices: &HbmTensor<i32, Chips, m![Rows, TopK, 1 # 2]>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
    live_rows: Option<&Value<Chips>>,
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

    if const {
        TopK::SIZE == 8
            && Experts::SIZE == 256
            && (Rows::SIZE == 16
                || Rows::SIZE == 32
                || Rows::SIZE == 64
                || Rows::SIZE == 128
                || Rows::SIZE == 256
                || Rows::SIZE == 512)
    } {
        #[derive(Clone, Debug)]
        struct BcastPerSl<R>(PhantomData<R>);
        impl<R: AxisName> AxisName for BcastPerSl<R> {
            const NAME: Ident = Ident::new("MoeBcastPerSl");
            const SIZE: usize = if R::SIZE >= 256 { R::SIZE / 256 } else { 1 };
        }
        #[derive(Clone, Debug)]
        struct BcastSl<R>(PhantomData<R>);
        impl<R: AxisName> AxisName for BcastSl<R> {
            const NAME: Ident = Ident::new("MoeBcastSl");
            const SIZE: usize = if R::SIZE >= 256 { 256 } else { R::SIZE };
        }
        #[derive(Clone, Debug)]
        struct BcastRep<R>(PhantomData<R>);
        impl<R: AxisName> AxisName for BcastRep<R> {
            const NAME: Ident = Ident::new("MoeBcastRep");
            const SIZE: usize = if R::SIZE >= 256 {
                1
            } else if R::SIZE > 0 && 256usize.is_multiple_of(R::SIZE) {
                256 / R::SIZE
            } else {
                1
            };
        }
        type Bps<R> = Symbol<BcastPerSl<R>>;
        type Bsl<R> = Symbol<BcastSl<R>>;
        type Brep<R> = Symbol<BcastRep<R>>;

        fn spread_bcast<Rows: AxisName, Experts: AxisName, Lane: M, Chips: M>(
            device: &mut Device,
            src: DmTensor<
                i32,
                Chips,
                CompactCl,
                m![{ Brep<Rows> }, { Bsl<Rows> }],
                m![{ Bps<Rows> }, { Lane }],
            >,
        ) -> DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![{ Brep<Rows> }, Rows, { Lane }]>
        {
            // SAFETY: `BcastRep * BcastSl == 256 == 16 * 16`.
            let g: DmTensor<i32, Chips, CompactCl, m![16, 16], m![{ Bps<Rows> }, { Lane }]> =
                unsafe { src.reshape() };
            let sp: DmTensor<
                i32,
                Chips,
                CompactCl,
                m![16, 16],
                m![{ Bps<Rows> }, 16, 16, { Lane }],
            > = device
                .sub
                .begin(g.view())
                .fetch::<m![{ Bps<Rows> }], Lane>()
                .switch::<m![16, 16], m![{ Bps<Rows> }, 16, 16]>(SwitchConfig::Broadcast01 {
                    slice1: 16,
                    slice0: 16,
                    time0: 1,
                })
                .collect::<m![{ Bps<Rows> }, 16, 16], Lane>()
                .commit_trim::<Lane>()
                .commit();
            // SAFETY: `BcastPerSl * 256 == BcastRep * Rows`, and copy 0 (`tile(0)`) holds rows `0..Rows`.
            unsafe { sp.reshape() }
        }

        // SAFETY: `Rows == BcastPerSl * BcastSl`, distributed across `BcastSl` slices (replicated `BcastRep`x).
        let r_in: DmTensor<
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, 2],
        > = unsafe {
            row_ranks
                .view()
                .reshape::<Chips, m![{ Bps<Rows> }, { Bsl<Rows> }, 2]>()
        }
        .to_dm(&mut device.tdma);
        // SAFETY: Odd lanes are unused padding (`1 # 2`).
        let r_1: DmTensorView<
            '_,
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, 1 # 2],
        > = unsafe { r_in.view().reshape() };
        let r_w: DmTensor<
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, 1 # 8],
        > = device
            .main
            .begin(r_1)
            .fetch::<m![{ Bps<Rows> }], m![1 # 2]>()
            .collect::<m![{ Bps<Rows> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let r_flat = spread_bcast::<Rows, Experts, m![1 # 8], Chips>(device, r_w);
        let r_p2: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
            device
                .main
                .begin(r_flat.view().tile::<m![{ Brep<Rows> }], 1, m![
                    { Brep<Rows> } = 1 # ({ Brep<Rows> }),
                    Rows,
                    1 # 8
                ]>(0))
                .fetch::<m![Rows], m![1 # 8]>()
                .collect::<m![Rows], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
                .commit_trim::<m![Rows % 2]>()
                .commit();
        // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
        let ranks_dm: ExpertPacked<i32, Experts, Rows, Chips> = unsafe { r_p2.reshape() };

        // SAFETY: First `TopK = 8` entries of `local_ids` hold `0..8`, broadcast via `m![32, TopK]`.
        let k_in: DmTensor<i32, Chips, CompactCl, m![32, TopK], m![2]> = unsafe {
            local_ids
                .view()
                .reshape::<Chips, m![Experts / TopK, TopK, 2]>()
        }
        .tile::<m![Experts / TopK], 1, m![Experts / TopK = 1 # (Experts / TopK), TopK, 2]>(0)
        .to_dm(&mut device.tdma);
        // SAFETY: Odd lanes are unused padding (`1 # 2`).
        let k_1: DmTensorView<'_, i32, Chips, CompactCl, m![32, TopK], m![1 # 2]> =
            unsafe { k_in.view().reshape() };
        let k_w: DmTensor<i32, Chips, CompactCl, m![32, 1, 8], m![1 # 8]> = {
            let d: DmTensor<i32, Chips, CompactCl, m![32, TopK], m![1 # 8]> = device
                .main
                .begin(k_1)
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, 8)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            // SAFETY: `m![32, TopK] == m![32, 1, 8]`.
            unsafe { d.reshape() }
        };
        let k_sp: DmTensor<i32, Chips, CompactCl, m![32, 1, 8], m![8, 1 # 8]> = device
            .sub
            .begin(k_w.view())
            .fetch::<m![1], m![1 # 8]>()
            .switch::<m![32, 1, 8], m![8]>(SwitchConfig::Broadcast01 {
                slice1: 1,
                slice0: 8,
                time0: 1,
            })
            .collect::<m![8], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: `m![32, 1, 8] == CompactSl<Experts>` and `8 == TopK`.
        let k_sl: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<Experts>, m![TopK, 1 # 8]> =
            unsafe { k_sp.view().reshape() };
        let k_tag_p2: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![TopK / 2, TopK % 2]> =
            device
                .main
                .begin(k_sl)
                .fetch::<m![TopK], m![1 # 8]>()
                .collect::<m![TopK], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .transpose::<m![TopK / 2], m![TopK % 2 # 8]>()
                .commit_trim::<m![TopK % 2]>()
                .commit();
        // SAFETY: `(TopK / 2, TopK % 2) == TopK == 8`.
        let k_tag_dm: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![TopK]> =
            unsafe { k_tag_p2.reshape() };
        let k_tag_vrf: VrfTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![TopK]> = device
            .sub
            .begin(k_tag_dm.view())
            .fetch::<m![1], m![TopK]>()
            .collect::<m![1], m![TopK]>()
            .to_vrf();

        // SAFETY: `Rows == BcastPerSl * BcastSl`, loaded once per slice group instead of 256x HBM broadcast.
        let i_in: DmTensor<
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, TopK, 2],
        > = unsafe {
            indices
                .view()
                .reshape::<Chips, m![{ Bps<Rows> }, { Bsl<Rows> }, TopK, 2]>()
        }
        .to_dm(&mut device.tdma);
        // SAFETY: Odd lanes are unused padding (`1 # 2`).
        let i_1: DmTensorView<
            '_,
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, TopK, 1 # 2],
        > = unsafe { i_in.view().reshape() };
        let i_p2: DmTensor<
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, TopK / 2, TopK % 2],
        > = device
            .main
            .begin(i_1)
            .fetch::<m![{ Bps<Rows> }, TopK], m![1 # 2]>()
            .collect::<m![{ Bps<Rows> }, TopK], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![{ Bps<Rows> }, TopK / 2], m![TopK % 2 # 8]>()
            .commit_trim::<m![TopK % 2]>()
            .commit();
        // SAFETY: `(TopK / 2, TopK % 2) == TopK`.
        let i_g: DmTensor<
            i32,
            Chips,
            CompactCl,
            m![{ Brep<Rows> }, { Bsl<Rows> }],
            m![{ Bps<Rows> }, TopK],
        > = unsafe { i_p2.reshape() };
        let idx_all = spread_bcast::<Rows, Experts, m![TopK], Chips>(device, i_g);
        let diff_rk: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows, TopK]> = device
            .main
            .begin(idx_all.view().tile::<m![{ Brep<Rows> }], 1, m![
                { Brep<Rows> } = 1 # ({ Brep<Rows> }),
                Rows,
                TopK
            ]>(0))
            .fetch::<m![Rows], m![TopK]>()
            .collect::<m![Rows], m![TopK]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
            .vector_final()
            .commit_trim::<m![TopK]>()
            .commit();
        let hk_p2: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
            device
                .main
                .begin(diff_rk.view())
                .fetch::<m![Rows], m![TopK]>()
                .collect::<m![Rows], m![TopK]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::rf(MATCHED, &k_tag_vrf))
                .vector_narrow_split::<m![Rows, TopK / 4], m![TopK % 4]>()
                .vector_intra_slice_reduce::<TopK, m![Rows], m![1 # 4]>(
                    IntraSliceReduceOpI32::AddSat,
                )
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .transpose::<m![Rows / 2], m![Rows % 2 # 8]>()
                .commit_trim::<m![Rows % 2]>()
                .commit();
        // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
        let hk_r: ExpertPacked<i32, Experts, Rows, Chips> = unsafe { hk_p2.reshape() };
        let ranks_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let raw_keys_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .main
            .begin(hk_r.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, 8)
            .vector_clip(ClipBinaryOpI32::AddFxp, &ranks_vrf)
            .vector_final()
            .to_vrf(&mut device.sub);
        let mut keys: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(hk_r.view())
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
                Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &raw_keys_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        if let Some(live) = live_rows {
            if (live.view().to_spm(&mut device.tdma) as usize) < Rows::SIZE {
                let mut live_dm: DmTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> =
                    DmTensor::new();
                live.view().to_dm_view(&mut device.tdma, live_dm.view_mut());
                // SAFETY: Every expert slice receives the same scalar `live_rows` count.
                let live_view: DmTensorView<
                    '_,
                    i32,
                    Chips,
                    CompactCl,
                    CompactSl<Experts>,
                    m![1 # 8],
                > = unsafe { live_dm.view().reshape() };
                let thresh_dm: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![1 # 8]> =
                    device
                        .main
                        .begin(live_view)
                        .fetch::<m![1], m![1 # 8]>()
                        .collect::<m![1], m![1 # 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_fxp_with_mode(
                            FxpBinaryOp::SubFxp,
                            BinaryArgMode::Mode10,
                            const { Rows::SIZE as i32 },
                        )
                        .vector_fxp(FxpBinaryOp::LeftShift, 8)
                        .vector_clip(ClipBinaryOpI32::Max, 0)
                        .vector_final()
                        .commit_trim::<m![1 # 8]>()
                        .commit();
                let thresh_vrf: ExpertRowOp<i32, Experts, Chips> = device
                    .sub
                    .begin(thresh_dm.view())
                    .fetch::<m![1], m![1 # 8]>()
                    .collect::<m![1], m![1 # 8]>()
                    .to_vrf();
                let diff: ExpertPacked<i32, Experts, Rows, Chips> = device
                    .main
                    .begin(keys.view())
                    .fetch::<m![Rows / 8], m![Rows % 8]>()
                    .collect::<m![Rows / 8], m![Rows % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_fxp(FxpBinaryOp::SubFxpSat, &thresh_vrf)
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
                    .begin(diff.view())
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
                        Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &keys_vrf),
                    )
                    .vector_final()
                    .commit_trim::<m![Rows % 8]>()
                    .commit();
            }
        }
        return (keys, ranks_dm);
    }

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
    // SAFETY: Dense `2` avoids 4-B strided HBM reads while preserving exact memory layout.
    let idx_1_dense: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, TopK, 2]> =
        unsafe { indices.view().reshape::<Chips, m![Rows, TopK, 2]>() }.to_dm(&mut device.tdma);
    let ranks_bcast: DmTensor<i32, Chips, Cluster, m![256], m![Rows / 2, Rows % 2]> =
        ranks_hbm.to_dm(&mut device.tdma);
    // SAFETY: Every slice holds the same packed shifted row ranks; `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
    let ranks_dm: ExpertPacked<i32, Experts, Rows, Chips> = unsafe { ranks_bcast.reshape() };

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
    let mut keys: ExpertPacked<i32, Experts, Rows, Chips> = if const { Rows::SIZE <= 128 } {
        // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
        let idx_hbm: HbmTensor<i32, Chips, m![TopK, Rows / 8, Rows % 8]> = unsafe {
            idx_packed_1.reshape::<Chips, Cluster, m![1 # 256], m![TopK, Rows / 8, Rows % 8]>()
        }
        .to_hbm(&mut device.tdma);
        let ids_raw: DmTensor<i32, Chips, Cluster, m![256], m![TopK, Rows / 8, Rows % 8]> =
            idx_hbm.to_dm(&mut device.tdma);
        // SAFETY: Every cluster and slice holds the same packed routing indices.
        let ids_all: DmTensorView<
            '_,
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
            m![TopK, Rows / 8, Rows % 8],
        > = unsafe { ids_raw.view().reshape() };
        let ranks_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(ranks_dm.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let col_0 = ids_all.tile::<m![TopK], 1, m![TopK = 1 # TopK, Rows / 8, Rows % 8]>(0);
        let diff_0: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(col_0)
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &target_vrf)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let mut keys_all: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(diff_0.view())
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
                Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &ranks_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();

        fn merge_full_k<
            Rows: AxisName,
            Experts: AxisName,
            TopK: AxisName,
            Chips: M,
            const K: usize,
        >(
            device: &mut Device,
            ids_all: &DmTensorView<
                '_,
                i32,
                Chips,
                CompactCl,
                CompactSl<Experts>,
                m![TopK, Rows / 8, Rows % 8],
            >,
            target_vrf: &ExpertRowOp<i32, Experts, Chips>,
            ranks_vrf: &ExpertPackedOp<i32, Experts, Rows, Chips>,
            keys_all: ExpertPacked<i32, Experts, Rows, Chips>,
        ) -> ExpertPacked<i32, Experts, Rows, Chips> {
            if const { K >= TopK::SIZE } {
                return keys_all;
            }
            let col_k = ids_all.tile::<m![TopK], 1, m![TopK = 1 # TopK, Rows / 8, Rows % 8]>(K);
            let diff: ExpertPacked<i32, Experts, Rows, Chips> = device
                .main
                .begin(col_k)
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, target_vrf)
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
            let keys_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
                .sub
                .begin(keys_all.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .to_vrf();
            device
                .main
                .begin(diff.view())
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
                    Branched::imm(NOT_MATCHED, -1).rf(MATCHED, ranks_vrf),
                )
                .vector_fxp(FxpBinaryOp::AddFxp, Branched::imm(MATCHED, K as i32))
                .vector_clip(ClipBinaryOpI32::Max, &keys_vrf)
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit()
        }

        const {
            assert!(TopK::SIZE <= 16, "const-unrolled TopK supports up to 16");
        }
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 1>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 2>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 3>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 4>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 5>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 6>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 7>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 8>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 9>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 10>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 11>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 12>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 13>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        keys_all = merge_full_k::<Rows, Experts, TopK, Chips, 14>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        );
        merge_full_k::<Rows, Experts, TopK, Chips, 15>(
            device,
            &ids_all,
            &target_vrf,
            &ranks_vrf,
            keys_all,
        )
    } else {
        // SAFETY: `(Rows / 2, Rows % 2) == (RowHalves, HalfRowsVecs, 8)`.
        let idx_packed_hbm: HbmTensor<i32, Chips, m![TopK, RowHalves, { Hrv<Rows> }, 8]> = unsafe {
            idx_packed_1
                .reshape::<Chips, Cluster, m![1 # 256], m![TopK, RowHalves, { Hrv<Rows> }, 8]>()
        }
        .to_hbm(&mut device.tdma);

        // SAFETY: `(Rows / 8, Rows % 8) == (RowHalves, HalfRowsVecs, 8)`.
        let ranks_halves: DmTensorView<
            '_,
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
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

        let run_half =
            |device: &mut Device,
             ids_raw: &DmTensor<i32, Chips, Cluster, m![256], m![TopK, { Hrv<Rows> }, 8]>,
             h: usize|
             -> ExpertHalfVec<i32, Experts, Rows, Chips> {
                // SAFETY: Every cluster and slice holds the same packed routing indices for this half.
                let ids_h: DmTensorView<
                    '_,
                    i32,
                    Chips,
                    CompactCl,
                    CompactSl<Experts>,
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

                fn merge_k<
                    Rows: AxisName,
                    Experts: AxisName,
                    TopK: AxisName,
                    Chips: M,
                    const K: usize,
                >(
                    device: &mut Device,
                    ids_h: &DmTensorView<
                        '_,
                        i32,
                        Chips,
                        CompactCl,
                        CompactSl<Experts>,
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

        idx_packed_hbm
            .view()
            .tile::<m![RowHalves], 1, m![TopK, RowHalves = 1 # RowHalves, { Hrv<Rows> }, 8]>(1)
            .to_dm_view(&mut device.tdma, ids_1.view_mut());
        let keys_0 = run_half(device, &ids_0, 0);
        let keys_1 = run_half(device, &ids_1, 1);
        let mut keys_halves: DmTensor<
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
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
        unsafe { keys_halves.reshape() }
    };
    if let Some(live) = live_rows {
        if (live.view().to_spm(&mut device.tdma) as usize) < Rows::SIZE {
            let mut live_dm: DmTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> = DmTensor::new();
            live.view().to_dm_view(&mut device.tdma, live_dm.view_mut());
            // SAFETY: Every expert slice receives the same scalar `live_rows` count.
            let live_view: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<Experts>, m![1 # 8]> =
                unsafe { live_dm.view().reshape() };
            let thresh_dm: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![1 # 8]> = device
                .main
                .begin(live_view)
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    const { Rows::SIZE as i32 },
                )
                .vector_fxp(FxpBinaryOp::LeftShift, 8)
                .vector_clip(ClipBinaryOpI32::Max, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let thresh_vrf: ExpertRowOp<i32, Experts, Chips> = device
                .sub
                .begin(thresh_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: ExpertPacked<i32, Experts, Rows, Chips> = device
                .main
                .begin(keys.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &thresh_vrf)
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
                .begin(diff.view())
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
                    Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &keys_vrf),
                )
                .vector_final()
                .commit_trim::<m![Rows % 8]>()
                .commit();
        }
    }
    (keys, ranks_dm)
}

fn gather_waves_all<Experts: AxisName, Chips: M>(
    device: &mut Device,
    waves_pair: &ExpertPair<i32, Experts, Chips>,
) -> DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> {
    let mut all: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> = DmTensor::new();
    waves_pair
        .view()
        .to_dm_view(&mut device.tdma, all.view_mut());
    all
}

fn count_waves_gt<Experts: AxisName, Chips: M>(
    device: &mut Device,
    all: &DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]>,
    thresh: i32,
) -> HbmTensor<i32, Chips, m![1]> {
    let cnt_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
        .main
        .begin(all.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(thresh),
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
    let mut out = HbmTensor::<i32, Chips, m![1]>::new();
    cnt_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
    out
}

fn wave_stats<Experts: AxisName, Chips: M>(
    device: &mut Device,
    waves_pair: &ExpertPair<i32, Experts, Chips>,
) -> (
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![1]>,
    HbmTensor<i32, Chips, m![1]>,
) {
    if const { Experts::SIZE == 256 } {
        // SAFETY: `Experts == 256` fills all 256 slices of Cluster 0.
        let waves_256: DmTensorView<'_, i32, Chips, CompactCl, m![256], m![1 # 2]> =
            unsafe { waves_pair.view().reshape() };
        let max_dm: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![1 # 2]> = device
            .main
            .begin(waves_256.clone())
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, 0)
            .vector_inter_slice_reduce::<m![1 # 256], m![1]>(InterSliceReduceOpI32::Max)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let mut max_hbm = HbmTensor::<i32, Chips, m![1]>::new();
        max_dm
            .view()
            .to_hbm_view(&mut device.tdma, max_hbm.view_mut());
        let count_gt = |device: &mut Device, thresh: i32| -> HbmTensor<i32, Chips, m![1]> {
            let cnt_dm: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![1 # 2]> = device
                .main
                .begin(waves_256.clone())
                .fetch::<m![1], m![1 # 2]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Greater(thresh),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
                .vector_inter_slice_reduce::<m![1 # 256], m![1]>(InterSliceReduceOpI32::AddSat)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            let mut out = HbmTensor::<i32, Chips, m![1]>::new();
            cnt_dm.view().to_hbm_view(&mut device.tdma, out.view_mut());
            out
        };
        let active_hbm = count_gt(device, 0);
        let overflow_hbm = count_gt(device, 1);
        return (max_hbm, active_hbm, overflow_hbm);
    }
    let all = gather_waves_all::<Experts, Chips>(device, waves_pair);
    let reduced: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 2]> = device
        .main
        .begin(all.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<Experts, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let mut max_hbm = HbmTensor::<i32, Chips, m![1]>::new();
    reduced
        .view()
        .to_hbm_view(&mut device.tdma, max_hbm.view_mut());
    let active_hbm = count_waves_gt::<Experts, Chips>(device, &all, 0);
    let overflow_hbm = count_waves_gt::<Experts, Chips>(device, &all, 1);
    (max_hbm, active_hbm, overflow_hbm)
}

#[derive(Clone, Debug)]
struct GroupCount<E>(PhantomData<E>);

impl<E: AxisName> AxisName for GroupCount<E> {
    const NAME: Ident = Ident::new("MoePairGroupCount");
    const SIZE: usize = E::SIZE / PairGroup::SIZE;
}

fn active_group_mask_into<Experts: AxisName, Chips: M>(
    device: &mut Device,
    all: &DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]>,
    reduced: &mut DmTensor<
        i32,
        Chips,
        Cluster,
        m![1 # 256],
        m![{ Symbol<GroupCount<Experts>> }, 1 # 2],
    >,
) -> usize {
    type Gc<E> = Symbol<GroupCount<E>>;
    const {
        assert!(PairGroup::SIZE == 16);
    }
    // SAFETY: `Experts == GroupCount * PairGroup` in contiguous expert order.
    let grouped = unsafe {
        all.view()
            .reshape::<Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, PairGroup, 1 # 2]>()
    };
    device
        .main
        .begin(grouped)
        .fetch::<m![{ Gc<Experts> }, PairGroup], m![1 # 2]>()
        .collect::<m![{ Gc<Experts> }, PairGroup], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<PairGroup, m![{ Gc<Experts> }], m![1 # 4]>(
            IntraSliceReduceOpI32::Max,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit_view(reduced.view_mut());

    let count_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
        .main
        .begin(reduced.view())
        .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
        .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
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
        .vector_intra_slice_reduce::<GroupCount<Experts>, m![1], m![1 # 4]>(
            IntraSliceReduceOpI32::AddSat,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    let mut count_hbm: Value<Chips> = HbmTensor::new();
    count_dm
        .view()
        .to_hbm_view(&mut device.tdma, count_hbm.view_mut());
    count_hbm.extent::<m![{ Gc<Experts> }]>()
}

fn compact_active_pair_groups<Experts: AxisName, Chips: M>(
    device: &mut Device,
    reduced: &DmTensor<
        i32,
        Chips,
        Cluster,
        m![1 # 256],
        m![{ Symbol<GroupCount<Experts>> }, 1 # 2],
    >,
    n_active: usize,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
) -> HbmTensor<i32, Chips, m![{ Symbol<GroupCount<Experts>> }, 1 # 2]> {
    type Gc<E> = Symbol<GroupCount<E>>;

    let ids_all: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> =
        local_ids.to_dm(&mut device.tdma);
    // SAFETY: `Experts == GroupCount * PairGroup`; min of each 16-expert block >> 4 is `0..GroupCount`.
    let ids_grouped = unsafe {
        ids_all
            .view()
            .reshape::<Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, PairGroup, 1 # 2]>()
    };
    let grp_ids_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 2]> = device
        .main
        .begin(ids_grouped)
        .fetch::<m![{ Gc<Experts> }, PairGroup], m![1 # 2]>()
        .collect::<m![{ Gc<Experts> }, PairGroup], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LogicRightShift, 4)
        .vector_narrow_trim::<m![1 # 4]>()
        .vector_intra_slice_reduce::<PairGroup, m![{ Gc<Experts> }], m![1 # 4]>(
            IntraSliceReduceOpI32::Min,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 2]>()
        .commit();
    let grp_ids_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 8]> =
        device
            .sub
            .begin(grp_ids_dm.view())
            .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
            .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
            .to_vrf();
    let sentinel = GroupCount::<Experts>::SIZE as i32;
    let mut eligible: DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 2]> =
        device
            .main
            .begin(reduced.view())
            .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
            .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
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
                Branched::imm(NOT_MATCHED, sentinel),
            )
            .vector_fxp(FxpBinaryOp::AddFxp, &grp_ids_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();

    let mut active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 2]> =
        DmTensor::new();
    for slot in 0..n_active {
        let best: DmTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .main
            .begin(eligible.view())
            .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
            .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_trim::<m![1 # 4]>()
            .vector_intra_slice_reduce::<GroupCount<Experts>, m![1], m![1 # 4]>(
                IntraSliceReduceOpI32::Min,
            )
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
            .commit_view(active_dm.view_mut().tile::<m![{ Gc<Experts> }], 1, m![
                { Gc<Experts> } = 1 #{!} ({ Gc<Experts> }),
                1 # 2
            ]>(slot));
        let best_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![1 # 8]> = device
            .sub
            .begin(best.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let diff: DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 2]> = device
            .main
            .begin(eligible.view())
            .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
            .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &best_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        let prev_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 1 # 8]> =
            device
                .sub
                .begin(eligible.view())
                .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
                .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
                .to_vrf();
        eligible = device
            .main
            .begin(diff.view())
            .fetch::<m![{ Gc<Experts> }], m![1 # 2]>()
            .collect::<m![{ Gc<Experts> }], m![1 # 8]>()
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
                Branched::imm(MATCHED, sentinel).rf(NOT_MATCHED, &prev_vrf),
            )
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
    }
    // SAFETY: dense `2` keeps the `1 # 2` padding slot for one contiguous aligned store.
    let active_dense: DmTensor<i32, Chips, Cluster, m![1 # 256], m![{ Gc<Experts> }, 2]> =
        unsafe { active_dm.reshape() };
    let active_hbm: HbmTensor<i32, Chips, m![{ Gc<Experts> }, 2]> =
        active_dense.to_hbm(&mut device.tdma);
    // SAFETY: odd lanes of `2` are `1 # 2` padding.
    unsafe { active_hbm.reshape() }
}

fn compact_active_experts_dm<Experts: AxisName, Chips: M, const MIN_WAVES: i32>(
    device: &mut Device,
    waves_pair: &ExpertPair<i32, Experts, Chips>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
) -> HbmTensor<i32, Chips, m![Experts]> {
    if const { Experts::SIZE == 256 } {
        axes![ActPos = 256];
        // SAFETY: `Experts == 256` maps one expert per slice across Cluster 0.
        let waves_256: DmTensorView<'_, i32, Chips, CompactCl, m![256], m![1 # 2]> =
            unsafe { waves_pair.view().reshape() };
        let active_vrf: VrfTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> = device
            .main
            .begin(waves_256)
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Greater(MIN_WAVES),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
            .vector_final()
            .to_vrf(&mut device.sub);

        let local_dm: DmTensor<i32, Chips, CompactCl, m![256], m![1 # 2]> =
            // SAFETY: `Experts == 256` matches 256 slices of Cluster 0.
            unsafe { local_ids.view().reshape::<Chips, m![256, 1 # 2]>() }.to_dm(&mut device.tdma);
        let id_1: DmTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> = device
            .main
            .begin(local_dm.view())
            .fetch::<m![1], m![1 # 2]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let id_m1_vrf: VrfTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> = device
            .main
            .begin(id_1.view())
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, 1)
            .vector_final()
            .to_vrf(&mut device.sub);
        // SAFETY: `m![256]` splits into `m![16, 16]` for Cluster 0 ring broadcast.
        let id_grid: DmTensorView<'_, i32, Chips, CompactCl, m![16, 16], m![1 # 8]> =
            unsafe { id_1.view().reshape() };
        let ids_grid: DmTensor<i32, Chips, CompactCl, m![16, 16], m![16, 16, 1 # 8]> = device
            .sub
            .begin(id_grid)
            .fetch::<m![1], m![1 # 8]>()
            .switch::<m![16, 16], m![16, 16]>(SwitchConfig::Broadcast01 {
                slice1: 16,
                slice0: 16,
                time0: 1,
            })
            .collect::<m![16, 16], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: `(16, 16) == ActPos == 256` in both slice and time axes.
        let ids_spread: DmTensor<i32, Chips, CompactCl, m![256], m![ActPos, 1 # 8]> =
            unsafe { ids_grid.reshape() };

        let end: DmTensor<i32, Chips, CompactCl, m![ActPos], m![1 # 8]> = device
            .main
            .begin(ids_spread.view())
            .fetch::<m![ActPos], m![1 # 8]>()
            .collect::<m![ActPos], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, &id_m1_vrf)
            .vector_fxp(FxpBinaryOp::LogicRightShift, 31)
            .vector_fxp(FxpBinaryOp::MulInt, &active_vrf)
            .vector_inter_slice_reduce::<m![ActPos], m![1]>(InterSliceReduceOpI32::AddSat)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        let pos_p2: DmTensor<i32, Chips, CompactCl, m![256], m![ActPos / 2, ActPos % 2]> = device
            .main
            .begin(ids_spread.view())
            .fetch::<m![ActPos], m![1 # 8]>()
            .collect::<m![ActPos], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![ActPos / 2], m![ActPos % 2 # 8]>()
            .commit_trim::<m![ActPos % 2]>()
            .commit();
        // SAFETY: `(ActPos / 2, ActPos % 2) == (ActPos / 8, ActPos % 8)`.
        let pos_dm: DmTensor<i32, Chips, CompactCl, m![256], m![ActPos / 8, ActPos % 8]> =
            unsafe { pos_p2.reshape() };
        // SAFETY: `ActPos == 256` matches the 256 slice axis.
        let end_256: DmTensorView<'_, i32, Chips, CompactCl, m![256], m![1 # 8]> =
            unsafe { end.view().reshape() };
        let end_vrf: VrfTensor<i32, Chips, CompactCl, m![256], m![1 # 8]> = device
            .sub
            .begin(end_256)
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .to_vrf();
        let ended: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![ActPos / 8, ActPos % 8]> =
            device
                .main
                .begin(pos_dm.view())
                .fetch::<m![ActPos / 8], m![ActPos % 8]>()
                .collect::<m![ActPos / 8], m![ActPos % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxp, &end_vrf)
                .vector_fxp(FxpBinaryOp::LogicRightShift, 31)
                .vector_inter_slice_reduce::<m![1 # 256], m![ActPos / 8]>(
                    InterSliceReduceOpI32::AddSat,
                )
                .vector_final()
                .commit_trim::<m![ActPos % 8]>()
                .commit();
        let sub_vrf: VrfTensor<i32, Chips, CompactCl, m![1 # 256], m![ActPos / 8, ActPos % 8]> =
            device
                .main
                .begin(ended.view())
                .fetch::<m![ActPos / 8], m![ActPos % 8]>()
                .collect::<m![ActPos / 8], m![ActPos % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(FxpBinaryOp::SubFxp, BinaryArgMode::Mode10, 256)
                .vector_final()
                .to_vrf(&mut device.sub);
        let active_dm: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![ActPos / 8, ActPos % 8]> =
            device
                .main
                .begin(ended.view())
                .fetch::<m![ActPos / 8], m![ActPos % 8]>()
                .collect::<m![ActPos / 8], m![ActPos % 8]>()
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
                    Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &sub_vrf),
                )
                .vector_final()
                .commit_trim::<m![ActPos % 8]>()
                .commit();
        // SAFETY: `(ActPos / 8, ActPos % 8) == Experts` on slice 0.
        let active_flat: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![Experts]> =
            unsafe { active_dm.reshape() };
        return active_flat.to_hbm(&mut device.tdma);
    }
    let waves_hbm: HbmTensor<i32, Chips, m![Experts, 1 # 2]> = waves_pair.to_hbm(&mut device.tdma);
    compact_active_experts::<Experts, Chips, MIN_WAVES>(device, &waves_hbm, local_ids)
}

fn compact_active_experts<Experts: AxisName, Chips: M, const MIN_WAVES: i32>(
    device: &mut Device,
    waves: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
) -> HbmTensor<i32, Chips, m![Experts]> {
    if const { Experts::SIZE == 256 } {
        let waves_dm: ExpertPair<i32, Experts, Chips> = waves.to_dm(&mut device.tdma);
        return compact_active_experts_dm::<Experts, Chips, MIN_WAVES>(
            device, &waves_dm, local_ids,
        );
    }
    let waves_1: DmTensor<i32, Chips, CompactCl, CompactSl<ConstLen<1>>, m![Experts, 1 # 2]> =
        waves.to_dm(&mut device.tdma);
    let ids_1: DmTensor<i32, Chips, CompactCl, CompactSl<ConstLen<1>>, m![Experts, 1 # 2]> =
        local_ids.to_dm(&mut device.tdma);
    let waves_p2: DmTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<ConstLen<1>>,
        m![Experts / 2, Experts % 2],
    > = device
        .main
        .begin(waves_1.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([
            Cmp::Greater(MIN_WAVES),
            Cmp::False,
            Cmp::False,
            Cmp::False,
        ]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(MATCHED, 1))
        .vector_final()
        .transpose::<m![Experts / 2], m![Experts % 2 # 8]>()
        .commit_trim::<m![Experts % 2]>()
        .commit();
    // SAFETY: `(Experts / 2, Experts % 2) == (Experts / 8, Experts % 8)`.
    let hit: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = unsafe { waves_p2.reshape() };
    let ids_p2: DmTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<ConstLen<1>>,
        m![Experts / 2, Experts % 2],
    > = device
        .main
        .begin(ids_1.view())
        .fetch::<m![Experts], m![1 # 2]>()
        .collect::<m![Experts], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![Experts / 2], m![Experts % 2 # 8]>()
        .commit_trim::<m![Experts % 2]>()
        .commit();
    // SAFETY: `(Experts / 2, Experts % 2) == (Experts / 8, Experts % 8)`.
    let iota: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = unsafe { ids_p2.reshape() };

    let mut ps = prefix_step::<Experts, ConstLen<1>, Chips, 1>(device, &hit);
    if const { 2 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 2>(device, &ps);
    }
    if const { 4 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 4>(device, &ps);
    }
    if const { 8 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 8>(device, &ps);
    }
    if const { 16 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 16>(device, &ps);
    }
    if const { 32 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 32>(device, &ps);
    }
    if const { 64 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 64>(device, &ps);
    }
    if const { 128 < Experts::SIZE } {
        ps = prefix_step::<Experts, ConstLen<1>, Chips, 128>(device, &ps);
    }

    let hit_vrf: ExpertPackedOp<i32, ConstLen<1>, Experts, Chips> = device
        .sub
        .begin(hit.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let excl: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
        .main
        .begin(ps.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &hit_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let excl_vrf: ExpertPackedOp<i32, ConstLen<1>, Experts, Chips> = device
        .sub
        .begin(excl.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let raw_sh: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
        .main
        .begin(iota.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &excl_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let sh_vrf: ExpertPackedOp<i32, ConstLen<1>, Experts, Chips> = device
        .sub
        .begin(raw_sh.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let packed_active: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
        .main
        .begin(iota.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 9)
        .vector_fxp(FxpBinaryOp::AddFxp, &sh_vrf)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    let packed_vrf: ExpertPackedOp<i32, ConstLen<1>, Experts, Chips> = device
        .sub
        .begin(packed_active.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .to_vrf();
    let mut state: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
        .main
        .begin(hit.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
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
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &packed_vrf),
        )
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();

    state = butterfly_step::<Experts, ConstLen<1>, Chips, 1>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 2>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 4>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 8>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 16>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 32>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 64>(device, state);
    state = butterfly_step::<Experts, ConstLen<1>, Chips, 128>(device, state);

    let active_packed: ExpertPacked<i32, ConstLen<1>, Experts, Chips> = device
        .main
        .begin(state.view())
        .fetch::<m![Experts / 8], m![Experts % 8]>()
        .collect::<m![Experts / 8], m![Experts % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::ArithRightShift, 9)
        .vector_final()
        .commit_trim::<m![Experts % 8]>()
        .commit();
    // SAFETY: `(Experts / 8, Experts % 8) == Experts` on slice 0.
    let active_flat: DmTensor<i32, Chips, CompactCl, m![1 # 256], m![Experts]> =
        unsafe { active_packed.reshape() };
    active_flat.to_hbm(&mut device.tdma)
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
    src: &DmTensorView<'_, D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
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
        &DmTensorView<'_, D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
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
        &DmTensorView<'_, D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
        &mut DmTensor<D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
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
    src: &DmTensorView<'_, D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, CompactCl, CompactSl<Experts>, m![{ Axis }, { Inner }]>,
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
            CompactCl,
            CompactSl<Experts>,
            m![Rows / 2, Rows % 2],
        > = unsafe { src.view().reshape() };
        let unpacked: DmTensor<
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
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
        let flat_in: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<Experts>, m![Rows, 1 # 2]> =
            unsafe { unpacked.view().reshape() };
        let mut flat_out: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows, 1 # 2]> =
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
        let repacked: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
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
            CompactCl,
            CompactSl<Experts>,
            m![Rows / 2, Rows % 2],
        > = unsafe { src.view().reshape() };
        // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
        let mut out_p: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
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

fn fast_prefix_step<
    Rows: AxisName,
    Experts: AxisName,
    Chips: M,
    const K: usize,
    const REM: usize,
>(
    device: &mut Device,
    ps: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    let lo_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 8 = ({ Cl<REM> }), Rows % 8],
    > = device
        .sub
        .begin(
            ps.view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(0)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .to_vrf();
    let mut out: ExpertPacked<i32, Experts, Rows, Chips> = DmTensor::new();
    device
        .main
        .begin(
            ps.view()
                .tile::<m![Rows / 8], K, m![Rows / 8 = ({ Cl<K> }) # (Rows / 8), Rows % 8]>(0)
                .unpad::<m![Rows / 8 = ({ Cl<K> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 8], K, m![Rows / 8 = ({ Cl<K> }) #{!} (Rows / 8), Rows % 8]>(0),
        );
    device
        .main
        .begin(
            ps.view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(K)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) #{!} (Rows / 8), Rows % 8]>(
                    K,
                ),
        );
    out
}

fn fast_prefix_step_p2<
    Rows: AxisName,
    Experts: AxisName,
    Chips: M,
    const K: usize,
    const REM: usize,
>(
    device: &mut Device,
    ps: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
    let ps_p2: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
        unsafe { ps.view().reshape() };
    let lo_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 2 = ({ Cl<REM> }), Rows % 2 # 8],
    > = device
        .sub
        .begin(
            ps_p2
                .clone()
                .tile::<m![Rows / 2], REM, m![Rows / 2 = ({ Cl<REM> }) # (Rows / 2), Rows % 2]>(0)
                .unpad::<m![Rows / 2 = ({ Cl<REM> }), Rows % 2]>(),
        )
        .fetch::<m![Rows / 2 = ({ Cl<REM> })], m![Rows % 2]>()
        .collect::<m![Rows / 2 = ({ Cl<REM> })], m![Rows % 2 # 8]>()
        .to_vrf();
    let mut out: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
        DmTensor::new();
    device
        .main
        .begin(
            ps_p2
                .clone()
                .tile::<m![Rows / 2], K, m![Rows / 2 = ({ Cl<K> }) # (Rows / 2), Rows % 2]>(0)
                .unpad::<m![Rows / 2 = ({ Cl<K> }), Rows % 2]>(),
        )
        .fetch::<m![Rows / 2 = ({ Cl<K> })], m![Rows % 2]>()
        .collect::<m![Rows / 2 = ({ Cl<K> })], m![Rows % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Rows % 2]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 2], K, m![Rows / 2 = ({ Cl<K> }) #{!} (Rows / 2), Rows % 2]>(0),
        );
    device
        .main
        .begin(
            ps_p2
                .tile::<m![Rows / 2], REM, m![Rows / 2 = ({ Cl<REM> }) # (Rows / 2), Rows % 2]>(K)
                .unpad::<m![Rows / 2 = ({ Cl<REM> }), Rows % 2]>(),
        )
        .fetch::<m![Rows / 2 = ({ Cl<REM> })], m![Rows % 2]>()
        .collect::<m![Rows / 2 = ({ Cl<REM> })], m![Rows % 2 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 2]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 2], REM, m![Rows / 2 = ({ Cl<REM> }) #{!} (Rows / 2), Rows % 2]>(
                    K,
                ),
        );
    // SAFETY: `(Rows / 2, Rows % 2) == (Rows / 8, Rows % 8)`.
    unsafe { out.reshape() }
}

fn fast_prefix_step_p1<Rows: AxisName, Experts: AxisName, Chips: M, const REM: usize>(
    device: &mut Device,
    ps: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    // SAFETY: `(Rows / 8, Rows % 8) == (Rows / 2, Rows % 2)`.
    let pairs_in: DmTensorView<
        '_,
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 2, Rows % 2],
    > = unsafe { ps.view().reshape() };
    let unpacked: DmTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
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
    let flat_in: DmTensorView<'_, i32, Chips, CompactCl, CompactSl<Experts>, m![Rows, 1 # 2]> =
        unsafe { unpacked.view().reshape() };
    let mut flat_out: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows, 1 # 2]> =
        DmTensor::new();
    if const { Rows::SIZE == 512 } {
        let lo0_vrf: VrfTensor<
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
            m![Rows = ({ Cl<255> }), 1 # 8],
        > = device
            .sub
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], 255, m![Rows = ({ Cl<255> }) # Rows, 1 # 2]>(0)
                    .unpad::<m![Rows = ({ Cl<255> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<255> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<255> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, 1 # 2]>(0)
                    .unpad::<m![Rows = 1, 1 # 2]>(),
            )
            .fetch::<m![Rows = 1], m![1 # 2]>()
            .collect::<m![Rows = 1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                flat_out
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, 1 # 2]>(0),
            );
        device
            .main
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], 255, m![Rows = ({ Cl<255> }) # Rows, 1 # 2]>(1)
                    .unpad::<m![Rows = ({ Cl<255> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<255> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<255> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &lo0_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                flat_out
                    .view_mut()
                    .tile::<m![Rows], 255, m![Rows = ({ Cl<255> }) #{!} Rows, 1 # 2]>(1),
            );
        let lo1_vrf: VrfTensor<
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
            m![Rows = ({ Cl<256> }), 1 # 8],
        > = device
            .sub
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], 256, m![Rows = ({ Cl<256> }) # Rows, 1 # 2]>(255)
                    .unpad::<m![Rows = ({ Cl<256> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<256> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<256> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(
                flat_in
                    .tile::<m![Rows], 256, m![Rows = ({ Cl<256> }) # Rows, 1 # 2]>(256)
                    .unpad::<m![Rows = ({ Cl<256> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<256> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<256> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &lo1_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                flat_out
                    .view_mut()
                    .tile::<m![Rows], 256, m![Rows = ({ Cl<256> }) #{!} Rows, 1 # 2]>(256),
            );
    } else {
        let lo_vrf: VrfTensor<
            i32,
            Chips,
            CompactCl,
            CompactSl<Experts>,
            m![Rows = ({ Cl<REM> }), 1 # 8],
        > = device
            .sub
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], REM, m![Rows = ({ Cl<REM> }) # Rows, 1 # 2]>(0)
                    .unpad::<m![Rows = ({ Cl<REM> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<REM> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<REM> })], m![1 # 8]>()
            .to_vrf();
        device
            .main
            .begin(
                flat_in
                    .clone()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, 1 # 2]>(0)
                    .unpad::<m![Rows = 1, 1 # 2]>(),
            )
            .fetch::<m![Rows = 1], m![1 # 2]>()
            .collect::<m![Rows = 1], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                flat_out
                    .view_mut()
                    .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, 1 # 2]>(0),
            );
        device
            .main
            .begin(
                flat_in
                    .tile::<m![Rows], REM, m![Rows = ({ Cl<REM> }) # Rows, 1 # 2]>(1)
                    .unpad::<m![Rows = ({ Cl<REM> }), 1 # 2]>(),
            )
            .fetch::<m![Rows = ({ Cl<REM> })], m![1 # 2]>()
            .collect::<m![Rows = ({ Cl<REM> })], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, &lo_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit_view(
                flat_out
                    .view_mut()
                    .tile::<m![Rows], REM, m![Rows = ({ Cl<REM> }) #{!} Rows, 1 # 2]>(1),
            );
    }
    let repacked: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Rows / 2, Rows % 2]> =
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
}

fn prefix_step<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    ps: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    if const { STEP >= Rows::SIZE } {
        device
            .main
            .begin(ps.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit()
    } else if const { Rows::SIZE == 512 && STEP == 1 } {
        fast_prefix_step_p1::<Rows, Experts, Chips, 255>(device, ps)
    } else if const { Rows::SIZE == 256 && STEP == 1 } {
        fast_prefix_step_p1::<Rows, Experts, Chips, 255>(device, ps)
    } else if const { Rows::SIZE == 128 && STEP == 1 } {
        fast_prefix_step_p1::<Rows, Experts, Chips, 127>(device, ps)
    } else if const { Rows::SIZE == 64 && STEP == 1 } {
        fast_prefix_step_p1::<Rows, Experts, Chips, 63>(device, ps)
    } else if const { Rows::SIZE == 16 && STEP == 1 } {
        fast_prefix_step_p1::<Rows, Experts, Chips, 15>(device, ps)
    } else if const { Rows::SIZE == 512 && STEP == 2 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 1, 255>(device, ps)
    } else if const { Rows::SIZE == 512 && STEP == 4 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 2, 254>(device, ps)
    } else if const { Rows::SIZE == 256 && STEP == 2 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 1, 127>(device, ps)
    } else if const { Rows::SIZE == 256 && STEP == 4 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 2, 126>(device, ps)
    } else if const { Rows::SIZE == 128 && STEP == 2 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 1, 63>(device, ps)
    } else if const { Rows::SIZE == 128 && STEP == 4 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 2, 62>(device, ps)
    } else if const { Rows::SIZE == 64 && STEP == 2 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 1, 31>(device, ps)
    } else if const { Rows::SIZE == 64 && STEP == 4 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 2, 30>(device, ps)
    } else if const { Rows::SIZE == 16 && STEP == 2 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 1, 7>(device, ps)
    } else if const { Rows::SIZE == 16 && STEP == 4 } {
        fast_prefix_step_p2::<Rows, Experts, Chips, 2, 6>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 63>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 2 } {
        fast_prefix_step::<Rows, Experts, Chips, 2, 62>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 4 } {
        fast_prefix_step::<Rows, Experts, Chips, 4, 60>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 8 } {
        fast_prefix_step::<Rows, Experts, Chips, 8, 56>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 16 } {
        fast_prefix_step::<Rows, Experts, Chips, 16, 48>(device, ps)
    } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 32 } {
        fast_prefix_step::<Rows, Experts, Chips, 32, 32>(device, ps)
    } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 31>(device, ps)
    } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 2 } {
        fast_prefix_step::<Rows, Experts, Chips, 2, 30>(device, ps)
    } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 4 } {
        fast_prefix_step::<Rows, Experts, Chips, 4, 28>(device, ps)
    } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 8 } {
        fast_prefix_step::<Rows, Experts, Chips, 8, 24>(device, ps)
    } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 16 } {
        fast_prefix_step::<Rows, Experts, Chips, 16, 16>(device, ps)
    } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 15>(device, ps)
    } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 2 } {
        fast_prefix_step::<Rows, Experts, Chips, 2, 14>(device, ps)
    } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 4 } {
        fast_prefix_step::<Rows, Experts, Chips, 4, 12>(device, ps)
    } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 8 } {
        fast_prefix_step::<Rows, Experts, Chips, 8, 8>(device, ps)
    } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 7>(device, ps)
    } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 2 } {
        fast_prefix_step::<Rows, Experts, Chips, 2, 6>(device, ps)
    } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 4 } {
        fast_prefix_step::<Rows, Experts, Chips, 4, 4>(device, ps)
    } else if const { Rows::SIZE / 8 == 4 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 3>(device, ps)
    } else if const { Rows::SIZE / 8 == 4 && STEP >= 8 && STEP / 8 == 2 } {
        fast_prefix_step::<Rows, Experts, Chips, 2, 2>(device, ps)
    } else if const { Rows::SIZE / 8 == 2 && STEP >= 8 && STEP / 8 == 1 } {
        fast_prefix_step::<Rows, Experts, Chips, 1, 1>(device, ps)
    } else {
        let shifted = shift_packed::<Rows, Experts, Chips, STEP>(device, ps, 0, false);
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
}

fn fast_butterfly_step<
    Rows: AxisName,
    Experts: AxisName,
    Chips: M,
    const K: usize,
    const REM: usize,
>(
    device: &mut Device,
    state: &ExpertPacked<i32, Experts, Rows, Chips>,
    bit: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    let state_hi_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 8 = ({ Cl<REM> }), Rows % 8],
    > = device
        .sub
        .begin(
            state
                .view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(K)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .to_vrf();
    let mv_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 8 = ({ Cl<REM> }), Rows % 8],
    > = device
        .main
        .begin(
            bit.view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(K)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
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
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &state_hi_vrf),
        )
        .vector_final()
        .to_vrf(&mut device.sub);
    let state_lo_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 8 = ({ Cl<REM> }), Rows % 8],
    > = device
        .sub
        .begin(
            state
                .view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(0)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .to_vrf();
    let mut out: ExpertPacked<i32, Experts, Rows, Chips> = DmTensor::new();
    device
        .main
        .begin(
            bit.view()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) # (Rows / 8), Rows % 8]>(0)
                .unpad::<m![Rows / 8 = ({ Cl<REM> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<REM> })], m![Rows % 8]>()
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
            Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &state_lo_vrf),
        )
        .vector_clip(ClipBinaryOpI32::Max, &mv_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 8], REM, m![Rows / 8 = ({ Cl<REM> }) #{!} (Rows / 8), Rows % 8]>(
                    0,
                ),
        );
    let state_tail_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Rows / 8 = ({ Cl<K> }), Rows % 8],
    > = device
        .sub
        .begin(
            state
                .view()
                .tile::<m![Rows / 8], K, m![Rows / 8 = ({ Cl<K> }) # (Rows / 8), Rows % 8]>(REM)
                .unpad::<m![Rows / 8 = ({ Cl<K> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
        .to_vrf();
    device
        .main
        .begin(
            bit.view()
                .tile::<m![Rows / 8], K, m![Rows / 8 = ({ Cl<K> }) # (Rows / 8), Rows % 8]>(REM)
                .unpad::<m![Rows / 8 = ({ Cl<K> }), Rows % 8]>(),
        )
        .fetch::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
        .collect::<m![Rows / 8 = ({ Cl<K> })], m![Rows % 8]>()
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
            Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &state_tail_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit_view(
            out.view_mut()
                .tile::<m![Rows / 8], K, m![Rows / 8 = ({ Cl<K> }) #{!} (Rows / 8), Rows % 8]>(REM),
        );
    out
}

fn butterfly_step<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
    device: &mut Device,
    state: ExpertPacked<i32, Experts, Rows, Chips>,
) -> ExpertPacked<i32, Experts, Rows, Chips> {
    if const { STEP >= Rows::SIZE } {
        state
    } else {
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
        if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 1 } {
            fast_butterfly_step::<Rows, Experts, Chips, 1, 63>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 2 } {
            fast_butterfly_step::<Rows, Experts, Chips, 2, 62>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 4 } {
            fast_butterfly_step::<Rows, Experts, Chips, 4, 60>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 8 } {
            fast_butterfly_step::<Rows, Experts, Chips, 8, 56>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 16 } {
            fast_butterfly_step::<Rows, Experts, Chips, 16, 48>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 64 && STEP >= 8 && STEP / 8 == 32 } {
            fast_butterfly_step::<Rows, Experts, Chips, 32, 32>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 1 } {
            fast_butterfly_step::<Rows, Experts, Chips, 1, 31>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 2 } {
            fast_butterfly_step::<Rows, Experts, Chips, 2, 30>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 4 } {
            fast_butterfly_step::<Rows, Experts, Chips, 4, 28>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 8 } {
            fast_butterfly_step::<Rows, Experts, Chips, 8, 24>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 32 && STEP >= 8 && STEP / 8 == 16 } {
            fast_butterfly_step::<Rows, Experts, Chips, 16, 16>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 1 } {
            fast_butterfly_step::<Rows, Experts, Chips, 1, 15>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 2 } {
            fast_butterfly_step::<Rows, Experts, Chips, 2, 14>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 4 } {
            fast_butterfly_step::<Rows, Experts, Chips, 4, 12>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 16 && STEP >= 8 && STEP / 8 == 8 } {
            fast_butterfly_step::<Rows, Experts, Chips, 8, 8>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 1 } {
            fast_butterfly_step::<Rows, Experts, Chips, 1, 7>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 2 } {
            fast_butterfly_step::<Rows, Experts, Chips, 2, 6>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 8 && STEP >= 8 && STEP / 8 == 4 } {
            fast_butterfly_step::<Rows, Experts, Chips, 4, 4>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 4 && STEP >= 8 && STEP / 8 == 1 } {
            fast_butterfly_step::<Rows, Experts, Chips, 1, 3>(device, &state, &bit)
        } else if const { Rows::SIZE / 8 == 4 && STEP >= 8 && STEP / 8 == 2 } {
            fast_butterfly_step::<Rows, Experts, Chips, 2, 2>(device, &state, &bit)
        } else {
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
            let moved_state =
                shift_packed::<Rows, Experts, Chips, STEP>(device, &move_state, -1, true);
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
    }
}

fn compute_prefix_waves<Rows: AxisName, Experts: AxisName, Wave: AxisName, Chips: M>(
    device: &mut Device,
    keys: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> (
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

    let mut ps = prefix_step::<Rows, Experts, Chips, 1>(device, &hit);
    if const { 2 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 2>(device, &ps);
    }
    if const { 4 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 4>(device, &ps);
    }
    if const { 8 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 8>(device, &ps);
    }
    if const { 16 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 16>(device, &ps);
    }
    if const { 32 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 32>(device, &ps);
    }
    if const { 64 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 64>(device, &ps);
    }
    if const { 128 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 128>(device, &ps);
    }
    if const { 256 < Rows::SIZE } {
        ps = prefix_step::<Rows, Experts, Chips, 256>(device, &ps);
    }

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
    (excl, waves_pair)
}

fn extract_wave0_hbm<
    Rows: AxisName,
    SlotRows: AxisName,
    Hidden: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
>(
    device: &mut Device,
    keys: &ExpertPacked<i32, Experts, Rows, Chips>,
    excl: &ExpertPacked<i32, Experts, Rows, Chips>,
    local_ids: &HbmTensor<i32, Chips, m![Experts, 1 # 2]>,
    gather_w0_dst: &mut HbmTensor<i32, Chips, m![Experts, Wave]>,
    scatter_w0_dst: &mut HbmTensor<i32, Chips, m![Experts, Wave]>,
) {
    let excl_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(excl.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let excl_act: ExpertPacked<i32, Experts, Rows, Chips> = device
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
            Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &excl_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();
    let keys_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let mut val_w0_1: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave, 1 # 2]> =
        DmTensor::new();

    fn extract_slot<Rows: AxisName, Experts: AxisName, Wave: AxisName, Chips: M, const S: usize>(
        device: &mut Device,
        excl_act: &ExpertPacked<i32, Experts, Rows, Chips>,
        keys_vrf: &ExpertPackedOp<i32, Experts, Rows, Chips>,
        dst: &mut DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave, 1 # 2]>,
    ) {
        if const { S < Wave::SIZE } {
            device
                .main
                .begin(excl_act.view())
                .fetch::<m![Rows / 8], m![Rows % 8]>()
                .collect::<m![Rows / 8], m![Rows % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Equal(S as i32),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(
                    LogicBinaryOpI32::BitOr,
                    Branched::imm(NOT_MATCHED, -1).rf(MATCHED, keys_vrf),
                )
                .vector_narrow_split::<m![Rows / 4], m![Rows % 4]>()
                .vector_intra_slice_reduce::<Rows, m![1], m![1 # 4]>(IntraSliceReduceOpI32::Max)
                .vector_widen_pad::<m![1 # 8]>()
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit_view(
                    dst.view_mut()
                        .tile::<m![Wave], 1, m![Wave = 1 #{!} Wave, 1 # 2]>(S),
                );
        }
    }

    extract_slot::<Rows, Experts, Wave, Chips, 0>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 1>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 2>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 3>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 4>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 5>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 6>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 7>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 8>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 9>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 10>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 11>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 12>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 13>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 14>(device, &excl_act, &keys_vrf, &mut val_w0_1);
    extract_slot::<Rows, Experts, Wave, Chips, 15>(device, &excl_act, &keys_vrf, &mut val_w0_1);

    let val_w0_p2: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 2, Wave % 2]> =
        device
            .main
            .begin(val_w0_1.view())
            .fetch::<m![Wave], m![1 # 2]>()
            .collect::<m![Wave], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
            .transpose::<m![Wave / 2], m![Wave % 2 # 8]>()
            .commit_trim::<m![Wave % 2]>()
            .commit();
    // SAFETY: `(Wave / 2, Wave % 2) == (Wave / 8, Wave % 8)`.
    let val_w0: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        unsafe { val_w0_p2.reshape() };

    let row_bytes = const { (Hidden::SIZE * size_of::<bf16>()) as i32 };
    let trash_base =
        const { ((SlotRows::SIZE * TopK::SIZE) * (Hidden::SIZE * size_of::<bf16>())) as i32 };

    let raw_row: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        device
            .main
            .begin(val_w0.view())
            .fetch::<m![Wave / 8], m![Wave % 8]>()
            .collect::<m![Wave / 8], m![Wave % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::LogicRightShift, 8)
            .vector_fxp_with_mode(
                FxpBinaryOp::SubFxp,
                BinaryArgMode::Mode10,
                const { (Rows::SIZE - 1) as i32 },
            )
            .vector_final()
            .commit_trim::<m![Wave % 8]>()
            .commit();
    let raw_row_vrf: VrfTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        device
            .sub
            .begin(raw_row.view())
            .fetch::<m![Wave / 8], m![Wave % 8]>()
            .collect::<m![Wave / 8], m![Wave % 8]>()
            .to_vrf();
    let src_row: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        device
            .main
            .begin(val_w0.view())
            .fetch::<m![Wave / 8], m![Wave % 8]>()
            .collect::<m![Wave / 8], m![Wave % 8]>()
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
            .commit_trim::<m![Wave % 8]>()
            .commit();
    device
        .main
        .begin(src_row.view())
        .fetch::<m![Wave / 8], m![Wave % 8]>()
        .collect::<m![Wave / 8], m![Wave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
        .vector_final()
        .commit_trim::<m![Wave % 8]>()
        .commit::<m![Wave]>()
        .view()
        .to_hbm_view(&mut device.tdma, gather_w0_dst.view_mut());

    let slot_base_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Wave / 8, Wave % 8],
    > = device
        .main
        .begin(src_row.view())
        .fetch::<m![Wave / 8], m![Wave % 8]>()
        .collect::<m![Wave / 8], m![Wave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, const { TopK::SIZE as i32 })
        .vector_final()
        .to_vrf(&mut device.sub);
    let scatter_active_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Wave / 8, Wave % 8],
    > = device
        .main
        .begin(val_w0.view())
        .fetch::<m![Wave / 8], m![Wave % 8]>()
        .collect::<m![Wave / 8], m![Wave % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0xFF)
        .vector_fxp(FxpBinaryOp::AddFxp, &slot_base_vrf)
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
        .vector_final()
        .to_vrf(&mut device.sub);

    // SAFETY: First `16` entries of `local_ids` hold `0..16`, broadcast via `m![16, 1, 16]` ring.
    let w_in: DmTensor<i32, Chips, CompactCl, m![16, 16], m![2]> =
        unsafe { local_ids.view().reshape::<Chips, m![Experts / 16, 16, 2]>() }
            .tile::<m![Experts / 16], 1, m![Experts / 16 = 1 # (Experts / 16), 16, 2]>(0)
            .to_dm(&mut device.tdma);
    // SAFETY: Odd lanes are unused padding (`1 # 2`).
    let w_1: DmTensorView<'_, i32, Chips, CompactCl, m![16, 16], m![1 # 2]> =
        unsafe { w_in.view().reshape() };
    let w_t: DmTensor<i32, Chips, CompactCl, m![16, 16], m![1 # 8]> = device
        .main
        .begin(w_1)
        .fetch::<m![1], m![1 # 2]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
        .vector_fxp(FxpBinaryOp::AddFxp, trash_base)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    // SAFETY: `m![16, 16] == m![16, 1, 16]`.
    let w_g: DmTensor<i32, Chips, CompactCl, m![16, 1, 16], m![1 # 8]> = unsafe { w_t.reshape() };
    let w_sp: DmTensor<i32, Chips, CompactCl, m![16, 1, 16], m![16, 1 # 8]> = device
        .sub
        .begin(w_g.view())
        .fetch::<m![1], m![1 # 8]>()
        .switch::<m![16, 1, 16], m![16]>(SwitchConfig::Broadcast01 {
            slice1: 1,
            slice0: 16,
            time0: 1,
        })
        .collect::<m![16], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit();
    axes![WaveBase = 16];
    // SAFETY: `Wave` divides `WaveBase = 16` (`8` or `16`), and tile 0 holds `0..Wave`.
    let w_sl = unsafe {
        w_sp.view()
            .reshape::<Chips, CompactCl, CompactSl<Experts>, m![WaveBase / Wave, Wave, 1 # 8]>()
    }
    .tile::<m![WaveBase / Wave], 1, m![WaveBase / Wave = 1 # (WaveBase / Wave), Wave, 1 # 8]>(0);
    let t_p2: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 2, Wave % 2]> = device
        .main
        .begin(w_sl)
        .fetch::<m![Wave], m![1 # 8]>()
        .collect::<m![Wave], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .transpose::<m![Wave / 2], m![Wave % 2 # 8]>()
        .commit_trim::<m![Wave % 2]>()
        .commit();
    // SAFETY: `(Wave / 2, Wave % 2) == (Wave / 8, Wave % 8)`.
    let trash_dm: DmTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        unsafe { t_p2.reshape() };
    let trash_vrf: VrfTensor<i32, Chips, CompactCl, CompactSl<Experts>, m![Wave / 8, Wave % 8]> =
        device
            .sub
            .begin(trash_dm.view())
            .fetch::<m![Wave / 8], m![Wave % 8]>()
            .collect::<m![Wave / 8], m![Wave % 8]>()
            .to_vrf();
    let kept_active_vrf: VrfTensor<
        i32,
        Chips,
        CompactCl,
        CompactSl<Experts>,
        m![Wave / 8, Wave % 8],
    > = device
        .main
        .begin(val_w0.view())
        .fetch::<m![Wave / 8], m![Wave % 8]>()
        .collect::<m![Wave / 8], m![Wave % 8]>()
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
        .to_vrf(&mut device.sub);
    device
        .main
        .begin(val_w0.view())
        .fetch::<m![Wave / 8], m![Wave % 8]>()
        .collect::<m![Wave / 8], m![Wave % 8]>()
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
        .vector_fxp(FxpBinaryOp::AddFxp, &kept_active_vrf)
        .vector_final()
        .commit_trim::<m![Wave % 8]>()
        .commit::<m![Wave]>()
        .view()
        .to_hbm_view(&mut device.tdma, scatter_w0_dst.view_mut());
}

fn finish_butterfly_waves<
    Rows: AxisName,
    SlotRows: AxisName,
    Hidden: AxisName,
    Experts: AxisName,
    TopK: AxisName,
    Wave: AxisName,
    Chips: M,
>(
    device: &mut Device,
    keys: &ExpertPacked<i32, Experts, Rows, Chips>,
    ranks_dm: &ExpertPacked<i32, Experts, Rows, Chips>,
    excl: &ExpertPacked<i32, Experts, Rows, Chips>,
) -> (
    ExpertPacked<i32, Experts, Rows, Chips>,
    ExpertPacked<i32, Experts, Rows, Chips>,
) {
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
    let sh_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .main
        .begin(iota.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::SubFxp, &excl_vrf)
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(excl_vrf);
    let packed_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .main
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::LeftShift, 9)
        .vector_fxp(FxpBinaryOp::AddFxp, &sh_vrf)
        .vector_final()
        .to_vrf(&mut device.sub);
    drop(sh_vrf);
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
    drop(packed_vrf);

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
        const { ((SlotRows::SIZE * TopK::SIZE) * (Hidden::SIZE * size_of::<bf16>())) as i32 };

    let raw_row_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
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
        .to_vrf(&mut device.sub);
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
    drop(raw_row_vrf);

    let slot_base_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .main
        .begin(src_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, const { TopK::SIZE as i32 })
        .vector_final()
        .to_vrf(&mut device.sub);
    let scatter_active_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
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
        .to_vrf(&mut device.sub);
    drop(slot_base_vrf);

    let trash_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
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
        .to_vrf(&mut device.sub);

    let kept_active_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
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
        .to_vrf(&mut device.sub);
    drop(scatter_active_vrf);
    let scatter_dm: ExpertPacked<i32, Experts, Rows, Chips> = device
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
        .vector_fxp(FxpBinaryOp::AddFxp, &kept_active_vrf)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    (src_row, scatter_dm)
}

fn combine_topk<Rows: AxisName, Hidden: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    slot_out: &HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
    weights: &HbmTensor<f32, Chips, m![Rows, TopK, 1 # 2]>,
    residual: Option<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
    live_rows: Option<&Value<Chips>>,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    type CombineCluster<R> = m![({ Cb<R> }) / 32 # 2];
    type CombineSlices<R, H> = m![({ Cb<R> }) % 32 / CombinePair, H / ({ Fc<H> })];
    // SAFETY: `PaddedBlocks * CombineBlock * TopK == SlotCap::SIZE`.
    let slots = unsafe {
        slot_out
            .view()
            .reshape::<Chips, m![{ Pb<Rows> }, { Cb<Rows> }, TopK, Hidden]>()
    };
    let live_blocks = Rows::SIZE / CombineBlock::<Rows>::SIZE;
    // SAFETY: `Rows` is a multiple of `CombineBlock`, and dense `2` enables contiguous HBM reads.
    let w_blocks = unsafe {
        weights
            .view()
            .reshape::<Chips, m![Rows / ({ Cb<Rows> }), { Cb<Rows> }, TopK, 2]>()
    };
    let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
    let mut run_general = true;
    if const { Rows::SIZE <= 512 } {
        if let (Some(res), Some(live)) = (residual, live_rows) {
            if (live.view().to_spm(&mut device.tdma) as usize) == 1 {
                run_general = false;
                type Row0Slices<H> = m![1 # 16, H / ({ Fc<H> })];
                // SAFETY: dense `2` enables contiguous HBM reads; odd lanes are unused padding.
                let w0_raw: DmTensor<f32, Chips, Cluster, m![1 # 16, 16], m![TopK, 2]> =
                    unsafe { weights.view().reshape::<Chips, m![Rows, TopK, 2]>() }
                        .tile::<m![Rows], 1, m![Rows = 1 # Rows, TopK, 2]>(0)
                        .to_dm(&mut device.tdma);
                // SAFETY: Every feature slice holds identical row-0 weights; odd lanes are padding.
                let w0_dm: DmTensor<f32, Chips, Cluster, Row0Slices<Hidden>, m![TopK, 1 # 2]> =
                    unsafe { w0_raw.reshape() };
                let w0_vrf: VrfTensor<f32, Chips, Cluster, Row0Slices<Hidden>, m![TopK, 1 # 8]> =
                    device
                        .sub
                        .begin(w0_dm.view())
                        .fetch::<m![TopK], m![1 # 2]>()
                        .collect::<m![TopK], m![1 # 8]>()
                        .to_vrf();
                let s0_dm: DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Row0Slices<Hidden>,
                    m![TopK, Hidden % ({ Fc<Hidden> })],
                > = slots
                    .tile::<m![{ Pb<Rows> }], 1, m![
                        { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                        { Cb<Rows> },
                        TopK,
                        Hidden
                    ]>(0)
                    .tile::<m![{ Cb<Rows> }], 1, m![
                        { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                        { Cb<Rows> } = 1 # ({ Cb<Rows> }),
                        TopK,
                        Hidden
                    ]>(0)
                    .to_dm(&mut device.tdma);
                let r0_dm: DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Row0Slices<Hidden>,
                    m![Hidden % ({ Fc<Hidden> })],
                > = res
                    .view()
                    .tile::<m![Rows], 1, m![Rows = 1 # Rows, Hidden]>(0)
                    .to_dm(&mut device.tdma);
                res.view().to_hbm_view(&mut device.tdma, output.view_mut());
                let r0_vrf: VrfTensor<
                    f32,
                    Chips,
                    Cluster,
                    Row0Slices<Hidden>,
                    m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8, Hidden % 8],
                > = device
                    .sub
                    .begin(r0_dm.view())
                    .fetch::<m![Hidden % ({ Fc<Hidden> }) / 16], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![Hidden % ({ Fc<Hidden> }) / 16, Hidden % 16 / 8], m![Hidden % 8]>(
                    )
                    .to_vrf();
                let out0_dm: DmTensor<
                    bf16,
                    Chips,
                    Cluster,
                    Row0Slices<Hidden>,
                    m![Hidden % ({ Fc<Hidden> })],
                > = device
                    .main
                    .begin(s0_dm.view())
                    .fetch::<m![Hidden % ({ Fc<Hidden> }) / 16, TopK], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        Hidden % ({ Fc<Hidden> }) / 16,
                        TopK,
                        Hidden % 16 / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        Hidden % ({ Fc<Hidden> }) / 16,
                        TopK,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w0_vrf)
                    .vector_intra_slice_reduce::<TopK, m![
                        Hidden % ({ Fc<Hidden> }) / 16,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![
                        Hidden % ({ Fc<Hidden> }) / 16,
                        Hidden % 16 / 8
                    ], m![Hidden % 8]>()
                    .vector_clip(ClipBinaryOpF32::Add, &r0_vrf)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit();
                out0_dm.view().to_hbm_view(
                    &mut device.tdma,
                    output
                        .view_mut()
                        .tile::<m![Rows], 1, m![Rows = 1 #{!} Rows, Hidden]>(0),
                );
            }
        }
    }
    if run_general {
        let w_all_dm: DmTensor<
            f32,
            Chips,
            CombineCluster<Rows>,
            m![({ Cb<Rows> }) % 32 / CombinePair, 16],
            m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, TopK, 2],
        > = w_blocks.to_dm(&mut device.tdma);
        // SAFETY: Every feature slice holds the same row weights; odd lanes are unused padding.
        let w_all_dm: DmTensor<
            f32,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, TopK, 1 # 2],
        > = unsafe { w_all_dm.reshape() };

        let live_mask: Option<
            DmTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, 1 # 2],
            >,
        > = live_rows.map(|live| {
            // SAFETY: `Rows` is a multiple of `CombineBlock`, and dense `2` enables contiguous reads.
            let ranks_raw: DmTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                m![({ Cb<Rows> }) % 32 / CombinePair, 16],
                m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, 2],
            > = unsafe {
                row_ranks
                    .view()
                    .reshape::<Chips, m![Rows / ({ Cb<Rows> }), { Cb<Rows> }, 2]>()
            }
            .to_dm(&mut device.tdma);
            // SAFETY: Every feature slice holds the same row rank; odd lanes are unused padding.
            let ranks_dm: DmTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, 1 # 2],
            > = unsafe { ranks_raw.reshape() };
            let live_bcast: DmTensor<i32, Chips, m![2], m![256], m![1 # 8]> = {
                let mut buf = DmTensor::new();
                live.view().to_dm_view(&mut device.tdma, buf.view_mut());
                buf
            };
            let live_raw: DmTensor<i32, Chips, CombineCluster<Rows>, m![256], m![1 # 8]> =
                if const { CombineBlock::<Rows>::SIZE == 64 } {
                    // SAFETY: `CombineCluster<Rows>` has 2 active clusters when `CombineBlock == 64`.
                    unsafe { live_bcast.reshape() }
                } else {
                    let mut cl0 = DmTensor::new();
                    live.view().to_dm_view(&mut device.tdma, cl0.view_mut());
                    cl0
                };
            // SAFETY: Every slice receives the same scalar `live_rows` count (`256 == CombineSlices`).
            let live_view: DmTensorView<
                '_,
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![1 # 8],
            > = unsafe { live_raw.view().reshape() };
            let thresh_dm: DmTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![1 # 8],
            > = device
                .main
                .begin(live_view)
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    const { Rows::SIZE as i32 },
                )
                .vector_fxp(FxpBinaryOp::LeftShift, 8)
                .vector_clip(ClipBinaryOpI32::Max, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
            let thresh_vrf: VrfTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![1 # 8],
            > = device
                .sub
                .begin(thresh_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
            let diff: DmTensor<
                i32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair, 1 # 2],
            > = device
                .main
                .begin(ranks_dm.view())
                .fetch::<m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair], m![1 # 2]>()
                .collect::<m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::SubFxpSat, &thresh_vrf)
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit();
            device
                .main
                .begin(diff.view())
                .fetch::<m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair], m![1 # 2]>()
                .collect::<m![Rows / ({ Cb<Rows> }), ({ Cb<Rows> }) % CombinePair], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([
                    Cmp::Less(0),
                    Cmp::False,
                    Cmp::False,
                    Cmp::False,
                ]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(NOT_MATCHED, -1))
                .vector_final()
                .commit_trim::<m![1 # 2]>()
                .commit()
        });

        let load_slots = |device: &mut Device,
                          blk: usize,
                          dst: &mut DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
        >,
                          res_dst: Option<
            &mut DmTensor<
                bf16,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
            >,
        >| {
            slots
                .tile::<m![{ Pb<Rows> }], 1, m![
                    { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                    { Cb<Rows> },
                    TopK,
                    Hidden
                ]>(blk)
                .to_dm_view(&mut device.tdma, dst.view_mut());
            if let (Some(res), Some(rd)) = (residual, res_dst) {
                // SAFETY: `Rows` splits into `Rows / CombineBlock` contiguous blocks of `CombineBlock`.
                unsafe {
                    res.view()
                        .reshape::<Chips, m![Rows / ({ Cb<Rows> }), { Cb<Rows> }, Hidden]>()
                }
                .tile::<m![Rows / ({ Cb<Rows> })], 1, m![
                    Rows / ({ Cb<Rows> }) = 1 # (Rows / ({ Cb<Rows> })),
                    { Cb<Rows> },
                    Hidden
                ]>(blk)
                .to_dm_view(&mut device.tdma, rd.view_mut());
            }
        };

        let reduce_block = |device: &mut Device,
                            blk: usize,
                            s_dm: &DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
        >,
                            res_dm: Option<
            &DmTensor<
                bf16,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
            >,
        >|
         -> DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
        > {
            let w_vrf: VrfTensor<
                f32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![({ Cb<Rows> }) % CombinePair, TopK, 1 # 8],
            > = device
                .sub
                .begin(w_all_dm.view().tile::<m![Rows / ({ Cb<Rows> })], 1, m![
                    Rows / ({ Cb<Rows> }) = 1 # (Rows / ({ Cb<Rows> })),
                    ({ Cb<Rows> }) % CombinePair,
                    TopK,
                    1 # 2
                ]>(blk))
                .fetch::<m![({ Cb<Rows> }) % CombinePair, TopK], m![1 # 2]>()
                .collect::<m![({ Cb<Rows> }) % CombinePair, TopK], m![1 # 8]>()
                .to_vrf();

            let res_vrf = res_dm.map(|rd| {
                let v: VrfTensor<
                f32,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![
                    ({ Cb<Rows> }) % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8,
                    Hidden % 8
                ],
            > = device
                .sub
                .begin(rd.view())
                .fetch::<m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> }) / 16], m![
                    Hidden % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    ({ Cb<Rows> }) % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8
                ], m![Hidden % 8]>()
                .to_vrf();
                v
            });

            let mask_vrf = live_mask.as_ref().map(|lm| {
                let v: VrfTensor<
                    i32,
                    Chips,
                    CombineCluster<Rows>,
                    CombineSlices<Rows, Hidden>,
                    m![({ Cb<Rows> }) % CombinePair, 1 # 8],
                > = device
                    .sub
                    .begin(lm.view().tile::<m![Rows / ({ Cb<Rows> })], 1, m![
                        Rows / ({ Cb<Rows> }) = 1 # (Rows / ({ Cb<Rows> })),
                        ({ Cb<Rows> }) % CombinePair,
                        1 # 2
                    ]>(blk))
                    .fetch::<m![({ Cb<Rows> }) % CombinePair], m![1 # 2]>()
                    .collect::<m![({ Cb<Rows> }) % CombinePair], m![1 # 8]>()
                    .to_vrf();
                v
            });

            let tagged = device
            .main
            .begin(s_dm.view())
            .fetch::<m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> }) / 16, TopK], m![
                Hidden % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![
                ({ Cb<Rows> }) % CombinePair,
                Hidden % ({ Fc<Hidden> }) / 16,
                TopK,
                Hidden % 16 / 8
            ], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
            let base = if let Some(ref mv) = mask_vrf {
                tagged
                    .vector_reinterpret::<i32>()
                    .vector_logic(LogicBinaryOpI32::BitAnd, mv)
                    .vector_reinterpret::<f32>()
                    .vector_narrow_split::<m![
                        ({ Cb<Rows> }) % CombinePair,
                        Hidden % ({ Fc<Hidden> }) / 16,
                        TopK,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                    .vector_intra_slice_reduce::<TopK, m![
                        ({ Cb<Rows> }) % CombinePair,
                        Hidden % ({ Fc<Hidden> }) / 16,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
            } else {
                tagged
                    .vector_narrow_split::<m![
                        ({ Cb<Rows> }) % CombinePair,
                        Hidden % ({ Fc<Hidden> }) / 16,
                        TopK,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                    .vector_intra_slice_reduce::<TopK, m![
                        ({ Cb<Rows> }) % CombinePair,
                        Hidden % ({ Fc<Hidden> }) / 16,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
            };

            let widened = base.vector_widen_concat::<m![
                ({ Cb<Rows> }) % CombinePair,
                Hidden % ({ Fc<Hidden> }) / 16,
                Hidden % 16 / 8
            ], m![Hidden % 8]>();

            if let Some(ref rv) = res_vrf {
                widened
                    .vector_clip(ClipBinaryOpF32::Add, rv)
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit()
            } else {
                widened
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit()
            }
        };

        let store_block =
            |device: &mut Device,
             blk: usize,
             reduced: &DmTensor<
                bf16,
                Chips,
                CombineCluster<Rows>,
                CombineSlices<Rows, Hidden>,
                m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
            >,
             output: &mut HbmTensor<bf16, Chips, m![Rows, Hidden]>| {
                // SAFETY: `Rows` splits into `Rows / CombineBlock` contiguous blocks of `CombineBlock`.
                let out_blocks = unsafe {
                    output
                        .view_mut()
                        .reshape::<Chips, m![Rows / ({ Cb<Rows> }), { Cb<Rows> }, Hidden]>()
                };
                reduced.view().to_hbm_view(
                    &mut device.tdma,
                    out_blocks.tile::<m![Rows / ({ Cb<Rows> })], 1, m![
                        Rows / ({ Cb<Rows> }) = 1 #{!} (Rows / ({ Cb<Rows> })),
                        { Cb<Rows> },
                        Hidden
                    ]>(blk),
                );
            };

        let mut s_a: DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
        > = DmTensor::new();
        let mut s_b: DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
        > = DmTensor::new();
        let mut res_a: DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
        > = DmTensor::new();
        let mut res_b: DmTensor<
            bf16,
            Chips,
            CombineCluster<Rows>,
            CombineSlices<Rows, Hidden>,
            m![({ Cb<Rows> }) % CombinePair, Hidden % ({ Fc<Hidden> })],
        > = DmTensor::new();

        if const {
            Rows::SIZE / CombineBlock::<Rows>::SIZE >= 2
                && (Rows::SIZE / CombineBlock::<Rows>::SIZE).is_multiple_of(2)
        } {
            load_slots(
                device,
                0,
                &mut s_a,
                residual.is_some().then_some(&mut res_a),
            );
            for pair in 0..(live_blocks / 2) {
                let b0 = 2 * pair;
                let b1 = 2 * pair + 1;
                load_slots(
                    device,
                    b1,
                    &mut s_b,
                    residual.is_some().then_some(&mut res_b),
                );
                let r0 = reduce_block(device, b0, &s_a, residual.is_some().then_some(&res_a));
                store_block(device, b0, &r0, &mut output);
                if b1 + 1 < live_blocks {
                    load_slots(
                        device,
                        b1 + 1,
                        &mut s_a,
                        residual.is_some().then_some(&mut res_a),
                    );
                }
                let r1 = reduce_block(device, b1, &s_b, residual.is_some().then_some(&res_b));
                store_block(device, b1, &r1, &mut output);
            }
        } else {
            for blk in 0..live_blocks {
                load_slots(
                    device,
                    blk,
                    &mut s_a,
                    residual.is_some().then_some(&mut res_a),
                );
                let r = reduce_block(device, blk, &s_a, residual.is_some().then_some(&res_a));
                store_block(device, blk, &r, &mut output);
            }
        }
    }

    output
}

fn combine_topk_halves<Rows: AxisName, Hidden: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    slot_out: &HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
    weights: &HbmTensor<f32, Chips, m![Rows, TopK, 1 # 2]>,
    residual: Option<&HbmTensor<bf16, Chips, m![Rows, Hidden]>>,
    row_ranks: &HbmTensor<i32, Chips, m![Rows, 1 # 2]>,
    live_rows: Option<&Value<Chips>>,
    mut on_half_ready: impl FnMut(
        &mut Device,
        usize,
        &HbmTensor<
            bf16,
            Chips,
            m![RowHalves, { Symbol<crate::tensor::parallel::Part<Rows, 4>> }, Hidden],
        >,
    ),
) {
    type CombineCluster = m![CombineRows / 32];
    type CombineSlices<H> = m![CombineRows % 32 / CombinePair, H / ({ Fc<H> })];
    type Quarter<R> = Symbol<crate::tensor::parallel::Part<R, 4>>;
    const {
        assert!(Rows::SIZE == 256 || Rows::SIZE == 512);
    }
    // SAFETY: `PaddedBlocks * CombineRows * TopK == SlotCap::SIZE`.
    let slots = unsafe {
        slot_out
            .view()
            .reshape::<Chips, m![{ Pb<Rows> }, CombineRows, TopK, Hidden]>()
    };
    // SAFETY: `Rows` is a multiple of `CombineRows`, and dense `2` enables contiguous HBM reads.
    let w_blocks = unsafe {
        weights
            .view()
            .reshape::<Chips, m![Rows / CombineRows, CombineRows, TopK, 2]>()
    };
    let w_all_dm: DmTensor<
        f32,
        Chips,
        CombineCluster,
        m![CombineRows % 32 / CombinePair, 16],
        m![Rows / CombineRows, CombineRows % CombinePair, TopK, 2],
    > = w_blocks.to_dm(&mut device.tdma);
    // SAFETY: Every feature slice holds the same row weights; odd lanes are unused padding.
    let w_all_dm: DmTensor<
        f32,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![Rows / CombineRows, CombineRows % CombinePair, TopK, 1 # 2],
    > = unsafe { w_all_dm.reshape() };

    let live_mask: Option<
        DmTensor<
            i32,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![Rows / CombineRows, CombineRows % CombinePair, 1 # 2],
        >,
    > = live_rows.map(|live| {
        // SAFETY: `Rows` is a multiple of `CombineRows`, and dense `2` enables contiguous reads.
        let ranks_raw: DmTensor<
            i32,
            Chips,
            CombineCluster,
            m![CombineRows % 32 / CombinePair, 16],
            m![Rows / CombineRows, CombineRows % CombinePair, 2],
        > = unsafe {
            row_ranks
                .view()
                .reshape::<Chips, m![Rows / CombineRows, CombineRows, 2]>()
        }
        .to_dm(&mut device.tdma);
        // SAFETY: Every feature slice holds the same row rank; odd lanes are unused padding.
        let ranks_dm: DmTensor<
            i32,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![Rows / CombineRows, CombineRows % CombinePair, 1 # 2],
        > = unsafe { ranks_raw.reshape() };
        let mut live_raw: DmTensor<i32, Chips, m![2], m![256], m![1 # 8]> = DmTensor::new();
        live.view()
            .to_dm_view(&mut device.tdma, live_raw.view_mut());
        // SAFETY: Both clusters and all 256 slices receive the same scalar `live_rows` count.
        let live_view: DmTensorView<
            '_,
            i32,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![1 # 8],
        > = unsafe { live_raw.view().reshape() };
        let thresh_dm: DmTensor<i32, Chips, CombineCluster, CombineSlices<Hidden>, m![1 # 8]> =
            device
                .main
                .begin(live_view)
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp_with_mode(
                    FxpBinaryOp::SubFxp,
                    BinaryArgMode::Mode10,
                    const { Rows::SIZE as i32 },
                )
                .vector_fxp(FxpBinaryOp::LeftShift, 8)
                .vector_clip(ClipBinaryOpI32::Max, 0)
                .vector_final()
                .commit_trim::<m![1 # 8]>()
                .commit();
        let thresh_vrf: VrfTensor<i32, Chips, CombineCluster, CombineSlices<Hidden>, m![1 # 8]> =
            device
                .sub
                .begin(thresh_dm.view())
                .fetch::<m![1], m![1 # 8]>()
                .collect::<m![1], m![1 # 8]>()
                .to_vrf();
        let diff: DmTensor<
            i32,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![Rows / CombineRows, CombineRows % CombinePair, 1 # 2],
        > = device
            .main
            .begin(ranks_dm.view())
            .fetch::<m![Rows / CombineRows, CombineRows % CombinePair], m![1 # 2]>()
            .collect::<m![Rows / CombineRows, CombineRows % CombinePair], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, &thresh_vrf)
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit();
        device
            .main
            .begin(diff.view())
            .fetch::<m![Rows / CombineRows, CombineRows % CombinePair], m![1 # 2]>()
            .collect::<m![Rows / CombineRows, CombineRows % CombinePair], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([
                Cmp::Less(0),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(NOT_MATCHED, -1))
            .vector_final()
            .commit_trim::<m![1 # 2]>()
            .commit()
    });

    let load_slots = |device: &mut Device,
                      blk: usize,
                      dst: &mut DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
    >,
                      res_dst: Option<
        &mut DmTensor<
            bf16,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
        >,
    >| {
        slots
            .tile::<m![{ Pb<Rows> }], 1, m![
                { Pb<Rows> } = 1 # ({ Pb<Rows> }),
                CombineRows,
                TopK,
                Hidden
            ]>(blk)
            .to_dm_view(&mut device.tdma, dst.view_mut());
        if let (Some(res), Some(rd)) = (residual, res_dst) {
            // SAFETY: `Rows` splits into `Rows / CombineRows` contiguous blocks of `CombineRows`.
            unsafe {
                res.view()
                    .reshape::<Chips, m![Rows / CombineRows, CombineRows, Hidden]>()
            }
            .tile::<m![Rows / CombineRows], 1, m![
                Rows / CombineRows = 1 # (Rows / CombineRows),
                CombineRows,
                Hidden
            ]>(blk)
            .to_dm_view(&mut device.tdma, rd.view_mut());
        }
    };

    let reduce_block = |device: &mut Device,
                        blk: usize,
                        s_dm: &DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
    >,
                        res_dm: Option<
        &DmTensor<
            bf16,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
        >,
    >|
     -> DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
    > {
        let w_vrf: VrfTensor<
            f32,
            Chips,
            CombineCluster,
            CombineSlices<Hidden>,
            m![CombineRows % CombinePair, TopK, 1 # 8],
        > = device
            .sub
            .begin(w_all_dm.view().tile::<m![Rows / CombineRows], 1, m![
                Rows / CombineRows = 1 # (Rows / CombineRows),
                CombineRows % CombinePair,
                TopK,
                1 # 2
            ]>(blk))
            .fetch::<m![CombineRows % CombinePair, TopK], m![1 # 2]>()
            .collect::<m![CombineRows % CombinePair, TopK], m![1 # 8]>()
            .to_vrf();
        let res_vrf: Option<
            VrfTensor<
                f32,
                Chips,
                CombineCluster,
                CombineSlices<Hidden>,
                m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8,
                    Hidden % 8
                ],
            >,
        > = res_dm.map(|r| {
            device
                .sub
                .begin(r.view())
                .fetch::<m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> }) / 16], m![
                    Hidden % 16
                ]>()
                .fetch_cast::<f32>()
                .collect::<m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8
                ], m![Hidden % 8]>()
                .to_vrf()
        });
        let mask_vrf = live_mask.as_ref().map(|lm| {
            let v: VrfTensor<
                i32,
                Chips,
                CombineCluster,
                CombineSlices<Hidden>,
                m![CombineRows % CombinePair, 1 # 8],
            > = device
                .sub
                .begin(lm.view().tile::<m![Rows / CombineRows], 1, m![
                    Rows / CombineRows = 1 # (Rows / CombineRows),
                    CombineRows % CombinePair,
                    1 # 2
                ]>(blk))
                .fetch::<m![CombineRows % CombinePair], m![1 # 2]>()
                .collect::<m![CombineRows % CombinePair], m![1 # 8]>()
                .to_vrf();
            v
        });
        let tagged = device
            .main
            .begin(s_dm.view())
            .fetch::<m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> }) / 16, TopK], m![
                Hidden % 16
            ]>()
            .fetch_cast::<f32>()
            .collect::<m![
                CombineRows % CombinePair,
                Hidden % ({ Fc<Hidden> }) / 16,
                TopK,
                Hidden % 16 / 8
            ], m![Hidden % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero);
        let base = if let Some(ref mv) = mask_vrf {
            tagged
                .vector_reinterpret::<i32>()
                .vector_logic(LogicBinaryOpI32::BitAnd, mv)
                .vector_reinterpret::<f32>()
                .vector_narrow_split::<m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    TopK,
                    Hidden % 16 / 8,
                    Hidden % 8 / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_intra_slice_reduce::<TopK, m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8,
                    Hidden % 8 / 4
                ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        } else {
            tagged
                .vector_narrow_split::<m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    TopK,
                    Hidden % 16 / 8,
                    Hidden % 8 / 4
                ], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &w_vrf)
                .vector_intra_slice_reduce::<TopK, m![
                    CombineRows % CombinePair,
                    Hidden % ({ Fc<Hidden> }) / 16,
                    Hidden % 16 / 8,
                    Hidden % 8 / 4
                ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
        };

        let widened = base.vector_widen_concat::<m![
            CombineRows % CombinePair,
            Hidden % ({ Fc<Hidden> }) / 16,
            Hidden % 16 / 8
        ], m![Hidden % 8]>();

        if let Some(ref rv) = res_vrf {
            widened
                .vector_clip(ClipBinaryOpF32::Add, rv)
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit()
        } else {
            widened
                .vector_final()
                .cast::<bf16, m![Hidden % 8 # 16]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit()
        }
    };

    let store_slot = |device: &mut Device,
                      slot: usize,
                      reduced: &DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
    >,
                      buf: &mut HbmTensor<
        bf16,
        Chips,
        m![RowHalves, { Quarter<Rows> }, Hidden],
    >| {
        // SAFETY: `[RowHalves, Quarter<Rows>]` splits into `(Rows / 2) / CombineRows` blocks.
        let blocks = unsafe {
            buf.view_mut()
                    .reshape::<Chips, m![{ Symbol<crate::tensor::parallel::Part<Rows, 2>> } / CombineRows, CombineRows, Hidden]>()
        };
        reduced.view().to_hbm_view(
                &mut device.tdma,
                blocks.tile::<m![{ Symbol<crate::tensor::parallel::Part<Rows, 2>> } / CombineRows], 1, m![
                    { Symbol<crate::tensor::parallel::Part<Rows, 2>> } / CombineRows = 1 #{!} ({ Symbol<crate::tensor::parallel::Part<Rows, 2>> } / CombineRows),
                    CombineRows,
                    Hidden
                ]>(slot),
            );
    };

    let mut s_a: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();
    let mut s_b: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, TopK, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();
    let mut res_a: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();
    let mut res_b: DmTensor<
        bf16,
        Chips,
        CombineCluster,
        CombineSlices<Hidden>,
        m![CombineRows % CombinePair, Hidden % ({ Fc<Hidden> })],
    > = DmTensor::new();

    let mut half0 = HbmTensor::<bf16, Chips, m![RowHalves, { Quarter<Rows> }, Hidden]>::new();
    let mut half1 = HbmTensor::<bf16, Chips, m![RowHalves, { Quarter<Rows> }, Hidden]>::new();

    if const { Rows::SIZE == 256 } {
        load_slots(
            device,
            0,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        load_slots(
            device,
            2,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        let r0 = reduce_block(device, 0, &s_a, residual.is_some().then_some(&res_a));
        store_slot(device, 0, &r0, &mut half0);
        load_slots(
            device,
            1,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        let r2 = reduce_block(device, 2, &s_b, residual.is_some().then_some(&res_b));
        store_slot(device, 1, &r2, &mut half0);
        on_half_ready(device, 0, &half0);
        let r1 = reduce_block(device, 1, &s_a, residual.is_some().then_some(&res_a));
        load_slots(
            device,
            3,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        store_slot(device, 0, &r1, &mut half1);
        let r3 = reduce_block(device, 3, &s_b, residual.is_some().then_some(&res_b));
        store_slot(device, 1, &r3, &mut half1);
        on_half_ready(device, 1, &half1);
    } else {
        load_slots(
            device,
            0,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        load_slots(
            device,
            1,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        let r0 = reduce_block(device, 0, &s_a, residual.is_some().then_some(&res_a));
        store_slot(device, 0, &r0, &mut half0);
        load_slots(
            device,
            4,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        let r1 = reduce_block(device, 1, &s_b, residual.is_some().then_some(&res_b));
        store_slot(device, 1, &r1, &mut half0);
        load_slots(
            device,
            5,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        let r4 = reduce_block(device, 4, &s_a, residual.is_some().then_some(&res_a));
        store_slot(device, 2, &r4, &mut half0);
        load_slots(
            device,
            2,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        let r5 = reduce_block(device, 5, &s_b, residual.is_some().then_some(&res_b));
        store_slot(device, 3, &r5, &mut half0);
        on_half_ready(device, 0, &half0);
        let r2 = reduce_block(device, 2, &s_a, residual.is_some().then_some(&res_a));
        load_slots(
            device,
            3,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        store_slot(device, 0, &r2, &mut half1);
        let r3 = reduce_block(device, 3, &s_b, residual.is_some().then_some(&res_b));
        load_slots(
            device,
            6,
            &mut s_a,
            residual.is_some().then_some(&mut res_a),
        );
        store_slot(device, 1, &r3, &mut half1);
        let r6 = reduce_block(device, 6, &s_a, residual.is_some().then_some(&res_a));
        load_slots(
            device,
            7,
            &mut s_b,
            residual.is_some().then_some(&mut res_b),
        );
        store_slot(device, 2, &r6, &mut half1);
        let r7 = reduce_block(device, 7, &s_b, residual.is_some().then_some(&res_b));
        store_slot(device, 3, &r7, &mut half1);
        on_half_ready(device, 1, &half1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `StackedSwiGlu` honors `Method<{ Context::Main }, { Transfer::Noop|Tdma }, { Quant::Fp8|Inherit }>` and plain env.
    #[test]
    fn stacked_swiglu_honors_method_and_plain_env() {
        axes![R = 64, H = 4096, I = 512, E = 64, K = 8, W = 32];
        type Leaf = StackedSwiGlu<R, H, I, E, K, W, Chip>;
        type MainFp8 = Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>;
        type MainNoop = Method<{ Context::Main }, { Transfer::Noop }, { Quant::Inherit }>;

        let _witness: fn(
            &mut Device,
            &Leaf,
            &HbmTensor<bf16, Chip, m![R, H]>,
            &Routes<R, K, Chip>,
        ) -> HbmTensor<bf16, Chip, m![R, H]> = |device, leaf, x, routes| {
            let _a = Module::forward(leaf, &mut *device, MainFp8::default(), &mut (), (x, routes));
            let _b = Module::forward(
                leaf,
                &mut *device,
                MainNoop::default(),
                &mut (),
                (x, routes),
            );
            Module::forward(leaf, device, (), &mut (), (x, routes))
        };
        let _ = _witness;
    }
}
