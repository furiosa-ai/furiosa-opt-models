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
use crate::schedule::algebra::{Context, Method, Quant, Transfer, impl_plain_env};
use crate::tensor::mapping::BroadcastClusters as Cluster;
use crate::tensor::memory::residency::Residency;
use crate::tensor::parallel::Chip;
use crate::{Module, Op};

const MATCHED: TagGuard = TagGuard::matches([One, Ignore, Ignore, Ignore]);
const NOT_MATCHED: TagGuard = TagGuard::matches([Zero, Ignore, Ignore, Ignore]);

axes![
    RowHalves = 2,
    CombineRows = 32,
    FeatureParts = 16,
    ClusterHalf = 2,
    SuperGroup = 8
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
struct PaddedBlocks<R>(PhantomData<R>);

impl<R: AxisName> AxisName for PaddedBlocks<R> {
    const NAME: Ident = Ident::new("PaddedBlocks");
    const SIZE: usize = {
        assert!(R::SIZE > 0 && R::SIZE.is_multiple_of(CombineRows::SIZE));
        R::SIZE / CombineRows::SIZE + 1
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
        let half_i = Half::<I>::SIZE;
        assert!(half_i.is_multiple_of(blocks * 16));
        half_i / blocks
    };
}

#[derive(Clone, Debug)]
pub struct GuReducePad<I>(PhantomData<I>);

impl<I: AxisName> AxisName for GuReducePad<I> {
    const NAME: Ident = Ident::new("GuReducePad");
    const SIZE: usize = {
        let active = Half::<I>::SIZE / 16;
        assert!(active > 0 && 256usize.is_multiple_of(active));
        256 / active
    };
}

#[derive(Clone, Debug)]
pub struct DownI16<I>(PhantomData<I>);

impl<I: AxisName> AxisName for DownI16<I> {
    const NAME: Ident = Ident::new("DownI16");
    const SIZE: usize = {
        let half_i = Half::<I>::SIZE;
        assert!(half_i >= 16 && half_i.is_multiple_of(16) && 256usize.is_multiple_of(half_i / 16));
        half_i / 16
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
pub struct DownHBlock4<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for DownHBlock4<H, I> {
    const NAME: Ident = Ident::new("DownHBlock4");
    const SIZE: usize = {
        let blk = DownHBlock::<H, I>::SIZE;
        assert!(H::SIZE.is_multiple_of(blk * 4));
        blk * 4
    };
}

#[derive(Clone, Debug)]
pub struct DownOutBlock<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for DownOutBlock<H, I> {
    const NAME: Ident = Ident::new("DownOutBlock");
    const SIZE: usize = {
        let blk = DownHBlock::<H, I>::SIZE;
        if blk < 128 && Half::<H>::SIZE.is_multiple_of(128) {
            128
        } else {
            blk
        }
    };
}

#[derive(Clone, Debug)]
pub struct DownOutParts<H, I>(PhantomData<(H, I)>);

impl<H: AxisName, I: AxisName> AxisName for DownOutParts<H, I> {
    const NAME: Ident = Ident::new("DownOutParts");
    const SIZE: usize = Half::<H>::SIZE / DownOutBlock::<H, I>::SIZE;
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
pub struct DownOutPad<H, I, W>(PhantomData<(H, I, W)>);

impl<H: AxisName, I: AxisName, W: AxisName> AxisName for DownOutPad<H, I, W> {
    const NAME: Ident = Ident::new("DownOutPad");
    const SIZE: usize = {
        let wg = W::SIZE / 8;
        let dop = DownOutParts::<H, I>::SIZE;
        assert!(256usize.is_multiple_of(dop * wg));
        256 / (dop * wg)
    };
}

#[derive(Clone, Debug)]
struct TotalWaveGroups<E, R, W>(PhantomData<(E, R, W)>);

impl<E: AxisName, R: AxisName, W: AxisName> AxisName for TotalWaveGroups<E, R, W> {
    const NAME: Ident = Ident::new("TotalWaveGroups");
    const SIZE: usize = {
        let total = E::SIZE * MaxWaves::<R, W>::SIZE;
        assert!(total.is_multiple_of(SuperGroup::SIZE));
        total / SuperGroup::SIZE
    };
}

#[derive(Clone, Debug)]
struct SwiGluExpGrp<W>(PhantomData<W>);

impl<W: AxisName> AxisName for SwiGluExpGrp<W> {
    const NAME: Ident = Ident::new("SwiGluExpGrp");
    const SIZE: usize = if SuperGroup::SIZE * W::SIZE * 16 * 4 <= 4096 {
        SuperGroup::SIZE
    } else {
        4
    };
}

#[derive(Clone, Debug)]
struct GuCopyParts<H>(PhantomData<H>);

impl<H: AxisName> AxisName for GuCopyParts<H> {
    const NAME: Ident = Ident::new("GuCopyParts");
    const SIZE: usize = H::SIZE / 32;
}

#[derive(Clone, Debug)]
pub struct DownOutGrpPad<H, I, W>(PhantomData<(H, I, W)>);

impl<H: AxisName, I: AxisName, W: AxisName> AxisName for DownOutGrpPad<H, I, W> {
    const NAME: Ident = Ident::new("DownOutGrpPad");
    const SIZE: usize = {
        let wg = W::SIZE / 8;
        let dop = DownOutParts::<H, I>::SIZE;
        assert!(256usize.is_multiple_of(dop * SuperGroup::SIZE * wg));
        256 / (dop * SuperGroup::SIZE * wg)
    };
}

#[derive(Clone, Debug)]
pub struct WgBatch<I, W>(PhantomData<(I, W)>);

impl<I: AxisName, W: AxisName> AxisName for WgBatch<I, W> {
    const NAME: Ident = Ident::new("WgBatch");
    const SIZE: usize = {
        let full = SuperGroup::SIZE * W::SIZE;
        let max_w = DownI16::<I>::SIZE * 8;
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

type Dogp<H, I, W> = Symbol<DownOutGrpPad<H, I, W>>;
type Wgb<I, W> = Symbol<WgBatch<I, W>>;
type Wgs<I, W> = Symbol<WgSteps<I, W>>;
type Twg<E, R, W> = Symbol<TotalWaveGroups<E, R, W>>;
type Mw<R, W> = Symbol<MaxWaves<R, W>>;
type Pb<R> = Symbol<PaddedBlocks<R>>;
type Sc<R, K> = Symbol<SlotCap<R, K>>;
type Fc<H> = Symbol<FeatureChunk<H>>;
type Hf<X> = Symbol<Half<X>>;
type Gb<H, I> = Symbol<GuBlock<H, I>>;
type Gp<I> = Symbol<GuReducePad<I>>;
type Di16<I> = Symbol<DownI16<I>>;
type Dhb<H, I> = Symbol<DownHBlock<H, I>>;
type Dhb4<H, I> = Symbol<DownHBlock4<H, I>>;
type Dob<H, I> = Symbol<DownOutBlock<H, I>>;
type Dhp<H, I> = Symbol<DownOutParts<H, I>>;
type Di<I, W> = Symbol<DownIdle<I, W>>;
type Dop<H, I, W> = Symbol<DownOutPad<H, I, W>>;
type BothClusters = m![2];
type Sgeg<W> = Symbol<SwiGluExpGrp<W>>;
type Gcp<H> = Symbol<GuCopyParts<H>>;

type GuCluster<I> = m![I / ({ Hf<I> })];
type GuSlices<H, I> = m![I % ({ Hf<I> }) / ({ Gb<H, I> }), H / 32];
type GuScaleCopySlices<H, I> = m![I % ({ Hf<I> }) / ({ Gb<H, I> }), { Gcp<H> }];
type GuKept<H, I> = m![I % ({ Hf<I> }) / ({ Gb<H, I> }), I % ({ Gb<H, I> }) / 16, 1 # ({ Gp<I> })];
type DownSlices<H, I> = m![
    H / ({ Dhb4<H, I> }),
    H % ({ Dhb4<H, I> }) / ({ Dhb<H, I> }),
    I % ({ Hf<I> }) / 16
];
type DownPartialKept<H, I, W> = m![
    H / ({ Dhb4<H, I> }),
    H % ({ Dhb4<H, I> }) / ({ Dhb<H, I> }),
    W / 8,
    1 # ({ Di<I, W> })
];
type DownOutCluster<H> = m![H / ({ Hf<H> })];
type DownOutSlices<H, I, W> = m![H % ({ Hf<H> }) / ({ Dob<H, I> }), W / 8, 1 # ({ Dop<H, I, W> })];
type DownOutGrpSlices<E, H, I, W> = m![
    H % ({ Hf<H> }) / ({ Dob<H, I> }),
    E % SuperGroup,
    W / 8,
    1 # ({ Dogp<H, I, W> })
];

/// Stacked FP8 E4M3 `gate_up` layout: `8x8` W8A8 fetch packets grouped by super-group, cluster, and slice.
pub type GuPackets<E, H, I> = m![
    E / SuperGroup,
    I / ({ Hf<I> }),
    I % ({ Hf<I> }) / ({ Gb<H, I> }),
    H / 32,
    E % SuperGroup,
    I % ({ Gb<H, I> }) / 16,
    Term,
    I % 16 / 8,
    H % 32 / 8,
    I % 8,
    H % 8
];

/// Stacked FP32 per-row scales for `gate_up`, grouped by slice for one-shot DM preload.
pub type GuScaleLayout<E, I> = m![I / ({ Hf<I> }), I % ({ Hf<I> }) / 16, E, Term, I % 16];

/// Stacked FP8 E4M3 `down` layout: `8x4` fetch packets grouped by super-group, `I` cluster, and 512 slices.
pub type DownPackets<E, H, I> = m![
    E / SuperGroup,
    I / ({ Hf<I> }),
    H / ({ Dhb4<H, I> }),
    H % ({ Dhb4<H, I> }) / ({ Dhb<H, I> }),
    I % ({ Hf<I> }) / 16,
    E % SuperGroup,
    H % ({ Dhb<H, I> }) / 8,
    I % 16 / 4,
    H % 8,
    I % 4
];

/// Stacked FP32 per-row scales for `down`, grouped by 256-B output cluster/slice for one-shot DM preload.
pub type DownScaleLayout<E, H, I> = m![
    H / ({ Hf<H> }),
    H % ({ Hf<H> }) / ({ Dob<H, I> }),
    E,
    H % ({ Dob<H, I> })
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
> StackedFp8<Experts, Hidden, Intermediate, Chips, GuCodes, GuScales, DownCodes, DownScales>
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
    Chips: M,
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
                matches!(QUANT, Quant::Fp8 | Quant::Inherit),
                "StackedSwiGlu requires Quant::Fp8 or Quant::Inherit"
            );
            assert!(Rows::SIZE >= 16 && Rows::SIZE <= 512 && Rows::SIZE.is_power_of_two());
            assert!(
                Experts::SIZE >= SuperGroup::SIZE * 2
                    && Experts::SIZE <= 256
                    && Experts::SIZE.is_multiple_of(SuperGroup::SIZE * 2)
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

        type GuCodesGrpDm<E, H, I, C> = DmTensor<
            f8e4m3,
            C,
            GuCluster<I>,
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
        type GuCodesDm<H, I, C> = DmTensor<
            f8e4m3,
            C,
            GuCluster<I>,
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
        type GatherXGrpDm<E, H, W, C> = DmTensor<
            bf16,
            C,
            BothClusters,
            m![256 / (H / 256) / SuperGroup, H / 256, E % SuperGroup],
            m![W, H % 256],
        >;
        type BatchXDm<H, W, C> =
            DmTensor<bf16, C, BothClusters, m![256 / (H / 32), H / 32], m![W, H % 32]>;
        type BatchXF8GrpDm<E, H, I, W, C> =
            DmTensor<f8e4m3, C, GuCluster<I>, GuSlices<H, I>, m![E % SuperGroup, W, H % 32]>;
        type BatchXF8Dm<H, I, W, C> =
            DmTensor<f8e4m3, C, GuCluster<I>, GuSlices<H, I>, m![W, H % 32]>;
        type XScaleKeptGrpDm<E, H, I, W, C> =
            DmTensor<f32, C, GuCluster<I>, GuKept<H, I>, m![E % SuperGroup, W]>;
        type XScaleKeptDm<H, I, W, C> = DmTensor<f32, C, GuCluster<I>, GuKept<H, I>, m![W]>;
        type DownCodesGrpDm<E, H, I, C> = DmTensor<
            f8e4m3,
            C,
            GuCluster<I>,
            DownSlices<H, I>,
            m![
                E % SuperGroup,
                H % ({ Dhb<H, I> }) / 8,
                I % 16 / 4,
                H % 8,
                I % 4
            ],
        >;
        type DownCodesDm<H, I, C> = DmTensor<
            f8e4m3,
            C,
            GuCluster<I>,
            DownSlices<H, I>,
            m![H % ({ Dhb<H, I> }) / 8, I % 16 / 4, H % 8, I % 4],
        >;
        type GuOutRawGrpDm<E, H, I, W, C> = DmTensor<
            f32,
            C,
            GuCluster<I>,
            GuKept<H, I>,
            m![E % SuperGroup, Term, I % 16 / 8, W / 8, I % 8, W % 8],
        >;
        type GuOutRawWgDm<H, I, W, C> = DmTensor<
            f32,
            C,
            GuCluster<I>,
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
        type GuOutDm<H, I, W, C> =
            DmTensor<bf16, C, GuCluster<I>, GuKept<H, I>, m![Term, W, I % 16]>;
        type MidGrpDm<E, H, I, W, C> =
            DmTensor<bf16, C, GuCluster<I>, GuKept<H, I>, m![E % SuperGroup, W, I % 16]>;
        type MidDm<H, I, W, C> = DmTensor<bf16, C, GuCluster<I>, GuKept<H, I>, m![W, I % 16]>;
        type MidLocalGrpDm<E, H, I, W, C> =
            DmTensor<bf16, C, GuCluster<I>, DownSlices<H, I>, m![E % SuperGroup, W, I % 16]>;
        type MidLocalDm<H, I, W, C> =
            DmTensor<bf16, C, GuCluster<I>, DownSlices<H, I>, m![W, I % 16]>;
        type DownPartialGrpDm<E, H, I, W, C> = DmTensor<
            bf16,
            C,
            GuCluster<I>,
            DownPartialKept<H, I, W>,
            m![E % SuperGroup, W % 8, H % ({ Dhb<H, I> })],
        >;
        type DownPartialDm<H, I, W, C> = DmTensor<
            bf16,
            C,
            GuCluster<I>,
            DownPartialKept<H, I, W>,
            m![W % 8, H % ({ Dhb<H, I> })],
        >;
        type DownPairGrpDm<E, H, I, W, C> = DmTensor<
            bf16,
            C,
            DownOutCluster<H>,
            DownOutGrpSlices<E, H, I, W>,
            m![I / ({ Hf<I> }), W % 8, H % ({ Dob<H, I> })],
        >;
        type DownPairDm<H, I, W, C> = DmTensor<
            bf16,
            C,
            DownOutCluster<H>,
            DownOutSlices<H, I, W>,
            m![I / ({ Hf<I> }), W % 8, H % ({ Dob<H, I> })],
        >;
        type DownOutGrpDm<E, H, I, W, C> = DmTensor<
            bf16,
            C,
            DownOutCluster<H>,
            DownOutGrpSlices<E, H, I, W>,
            m![W % 8, H % ({ Dob<H, I> })],
        >;
        type DownOutDm<H, I, W, C> = DmTensor<
            bf16,
            C,
            DownOutCluster<H>,
            DownOutSlices<H, I, W>,
            m![W % 8, H % ({ Dob<H, I> })],
        >;

        let (keys, ranks_dm) = build_keys_packed::<Rows, Experts, TopK, Chips>(
            device,
            &routes.indices,
            self.local_ids.borrow(),
            self.row_ranks.borrow(),
        );
        let (gather_dm, scatter_dm, waves_pair) =
            compact_keys_to_waves::<Rows, Hidden, Experts, TopK, Wave, Chips>(
                device, &keys, &ranks_dm,
            );
        let (max_waves_hbm, min_waves_hbm, num_active_hbm) =
            wave_stats::<Experts, Chips>(device, &waves_pair);

        let mut slot_out = HbmTensor::<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>::new();
        let gu_codes_all = self.weights.gate_up_codes.borrow();
        let gu_scales_all = self.weights.gate_up_scales.borrow();
        let down_codes_all = self.weights.down_codes.borrow();
        let down_scales_all = self.weights.down_scales.borrow();

        let gu_scales_raw: DmTensor<
            f32,
            Chips,
            GuCluster<Intermediate>,
            m![Intermediate % ({ Hf<Intermediate> }) / 16, 1 # ({ Gp<Intermediate> })],
            m![Experts, Term, Intermediate % 16],
        > = gu_scales_all.to_dm(&mut device.tdma);
        // SAFETY: `I % Half / 16 == (I % Half / GuBlock, I % GuBlock / 16)` preserves slice order.
        let gu_scales_all_dm: DmTensor<
            f32,
            Chips,
            GuCluster<Intermediate>,
            GuKept<Hidden, Intermediate>,
            m![Experts, Term, Intermediate % 16],
        > = unsafe { gu_scales_raw.reshape() };

        type XTrf<H, I, W, C> =
            TrfTensor<f8e4m3, C, GuCluster<I>, GuSlices<H, I>, m![W % 8], m![W / 8, H % 32]>;
        type GuScaleVrf<H, I, C> =
            VrfTensor<f32, C, GuCluster<I>, GuKept<H, I>, m![Term, I % 16 / 8, I % 8]>;
        type GuActScaleVrf<H, I, W, C> =
            VrfTensor<f32, C, GuCluster<I>, GuKept<H, I>, m![W / 8, W % 8]>;
        type MidTrf<H, I, W, C> =
            TrfTensor<bf16, C, GuCluster<I>, DownSlices<H, I>, m![W % 8], m![W / 8, I % 16]>;

        type UnpackedXGrpDm<E, H, I, W, C> = DmTensor<
            bf16,
            C,
            GuCluster<I>,
            GuSlices<H, I>,
            m![W, H % 32 / 16, E % SuperGroup, H % 16],
        >;

        fn unpack_x_grp<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
        >(
            device: &mut Device,
            gathered: &GatherXGrpDm<Experts, Hidden, Wave, Chips>,
        ) -> UnpackedXGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
            // SAFETY: `H % 256 == (H % 256 / 32, H % 32)` preserves contiguous slice layout.
            let split: DmTensorView<
                '_,
                bf16,
                Chips,
                BothClusters,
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
                BothClusters,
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
            // SAFETY: `(H / 256, H % 256 / 32) == H / 32` and both clusters hold identical rows.
            unsafe { unpacked.reshape() }
        }

        fn quantize_unpacked_into<
            Experts: AxisName,
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
        >(
            device: &mut Device,
            unpacked: &UnpackedXGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
            coded: &mut BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
            scales_kept: &mut XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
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
                GuCluster<Intermediate>,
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
                GuCluster<Intermediate>,
                GuSlices<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave],
            > = unsafe { scales_rep.view().reshape() };
            let inv_factors: VrfTensor<
                f32,
                Chips,
                GuCluster<Intermediate>,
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
                .vector_narrow_split::<m![Experts % SuperGroup, Wave, Hidden % 32 / 4], m![Hidden % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &inv_factors)
                .vector_widen_concat::<m![Experts % SuperGroup, Wave, Hidden % 32 / 8], m![Hidden % 8]>()
                .vector_final()
                .cast::<f8e4m3, m![Hidden % 8 # 32]>()
                .commit_trim::<m![Hidden % 8]>()
                .commit_view(coded.view_mut());
            // SAFETY: `(Wave / 2, Wave % 2) == Wave`.
            let scales_flat: DmTensorView<
                '_,
                f32,
                Chips,
                GuCluster<Intermediate>,
                GuScaleCopySlices<Hidden, Intermediate>,
                m![Experts % SuperGroup, Wave],
            > = unsafe { scales_rep.view().reshape() };
            scales_flat
                .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                    Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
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
        >(
            device: &mut Device,
            gathered: &GatherXGrpDm<Experts, Hidden, Wave, Chips>,
            coded: &mut BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
            scales_kept: &mut XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
        ) {
            let unpacked =
                unpack_x_grp::<Experts, Hidden, Intermediate, Wave, Chips>(device, gathered);
            quantize_unpacked_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                device,
                &unpacked,
                coded,
                scales_kept,
            );
        }

        fn load_x_f8_trf<Hidden: AxisName, Intermediate: AxisName, Wave: AxisName, Chips: M>(
            device: &mut Device,
            batch_x_f8_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                GuCluster<Intermediate>,
                GuSlices<Hidden, Intermediate>,
                m![Wave, Hidden % 32],
            >,
        ) -> XTrf<Hidden, Intermediate, Wave, Chips> {
            device
                .sub
                .begin(batch_x_f8_view)
                .fetch::<m![Wave % 8, Wave / 8], m![Hidden % 32]>()
                .collect::<m![Wave % 8, Wave / 8], m![Hidden % 32]>()
                .to_trf()
        }

        fn load_gu_scale_vrf<
            Hidden: AxisName,
            Intermediate: AxisName,
            Experts: AxisName,
            Chips: M,
        >(
            device: &mut Device,
            gu_scales_all_dm: &DmTensor<
                f32,
                Chips,
                GuCluster<Intermediate>,
                GuKept<Hidden, Intermediate>,
                m![Experts, Term, Intermediate % 16],
            >,
            e: usize,
        ) -> GuScaleVrf<Hidden, Intermediate, Chips> {
            device
                .sub
                .begin(gu_scales_all_dm.view().tile::<m![Experts], 1, m![
                    Experts = 1 # Experts,
                    Term,
                    Intermediate % 16
                ]>(e))
                .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                .to_vrf()
        }

        fn load_gu_act_scale_vrf<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
        >(
            device: &mut Device,
            act_scales_view: DmTensorView<
                '_,
                f32,
                Chips,
                GuCluster<Intermediate>,
                GuKept<Hidden, Intermediate>,
                m![Wave],
            >,
        ) -> GuActScaleVrf<Hidden, Intermediate, Wave, Chips> {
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
            OutEl: M,
        >(
            device: &mut Device,
            gu_codes_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                GuCluster<Intermediate>,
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
            x_trf: &XTrf<Hidden, Intermediate, Wave, Chips>,
            gu_scale_vrf: &GuScaleVrf<Hidden, Intermediate, Chips>,
            act_scale_vrf: &GuActScaleVrf<Hidden, Intermediate, Wave, Chips>,
            out: DmTensorViewMut<
                '_,
                bf16,
                Chips,
                GuCluster<Intermediate>,
                GuKept<Hidden, Intermediate>,
                OutEl,
            >,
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
            OutEl: M,
        >(
            device: &mut Device,
            gu_codes_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                GuCluster<Intermediate>,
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
            x_trf: &XTrf<Hidden, Intermediate, Wave, Chips>,
            out: DmTensorViewMut<
                '_,
                f32,
                Chips,
                GuCluster<Intermediate>,
                GuKept<Hidden, Intermediate>,
                OutEl,
            >,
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

        fn load_mid_trf<Hidden: AxisName, Intermediate: AxisName, Wave: AxisName, Chips: M>(
            device: &mut Device,
            mid_local_view: DmTensorView<
                '_,
                bf16,
                Chips,
                GuCluster<Intermediate>,
                DownSlices<Hidden, Intermediate>,
                m![Wave, Intermediate % 16],
            >,
        ) -> MidTrf<Hidden, Intermediate, Wave, Chips> {
            device
                .sub
                .begin(mid_local_view)
                .fetch::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
                .collect::<m![Wave % 8, Wave / 8], m![Intermediate % 16]>()
                .to_trf()
        }

        fn contract_down_main<
            Hidden: AxisName,
            Intermediate: AxisName,
            Wave: AxisName,
            Chips: M,
            OutEl: M,
        >(
            device: &mut Device,
            down_codes_view: DmTensorView<
                '_,
                f8e4m3,
                Chips,
                GuCluster<Intermediate>,
                DownSlices<Hidden, Intermediate>,
                m![
                    Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                    Intermediate % 16 / 4,
                    Hidden % 8,
                    Intermediate % 4
                ],
            >,
            mid_trf: &MidTrf<Hidden, Intermediate, Wave, Chips>,
            out: DmTensorViewMut<
                '_,
                bf16,
                Chips,
                GuCluster<Intermediate>,
                DownPartialKept<Hidden, Intermediate, Wave>,
                OutEl,
            >,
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
                    DownPartialKept<Hidden, Intermediate, Wave>,
                    m![Hidden % ({ Dhb<Hidden, Intermediate> }) / 8, Hidden % 8],
                >(InterSliceReduceOpF32::Add)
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

        let gather_grp =
            |device: &mut Device,
             g_offs: &HbmTensor<i32, Chips, m![Experts % SuperGroup, Wave]>,
             dst: &mut GatherXGrpDm<Experts, Hidden, Wave, Chips>| {
                x.view()
                    .gather::<m![Rows], m![Hidden]>()
                    .by_byte_offsets::<m![Experts % SuperGroup, Wave]>(g_offs)
                    .to_dm_view(&mut device.tdma, dst.view_mut());
            };

        // SAFETY: `Experts` is a multiple of `SuperGroup`.
        let gu_scales_grp: DmTensorView<
            '_,
            f32,
            Chips,
            GuCluster<Intermediate>,
            GuKept<Hidden, Intermediate>,
            m![
                Experts / SuperGroup,
                Experts % SuperGroup,
                Term,
                Intermediate % 16
            ],
        > = unsafe { gu_scales_all_dm.view().reshape() };

        let run_swiglu_scaled_grp =
            |device: &mut Device,
             gu_out: &GuOutRawGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
             x_scales: &XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
             grp: usize|
             -> MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
                let s_grp = gu_scales_grp.tile::<m![Experts / SuperGroup], 1, m![
                    Experts / SuperGroup = 1 # (Experts / SuperGroup),
                    Experts % SuperGroup,
                    Term,
                    Intermediate % 16
                ]>(grp);
                let act_vrf: VrfTensor<
                    f32,
                    Chips,
                    GuCluster<Intermediate>,
                    GuKept<Hidden, Intermediate>,
                    m![Experts % SuperGroup, Wave / 8, Wave % 8],
                > = device
                    .sub
                    .begin(x_scales.view())
                    .fetch::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                    .collect::<m![Experts % SuperGroup, Wave / 8], m![Wave % 8]>()
                    .to_vrf();
                let s_vrf: VrfTensor<
                    f32,
                    Chips,
                    GuCluster<Intermediate>,
                    GuKept<Hidden, Intermediate>,
                    m![Experts % SuperGroup, Term, Intermediate % 16 / 8, Intermediate % 8],
                > = device
                    .sub
                    .begin(s_grp)
                    .fetch::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                    .collect::<m![Experts % SuperGroup, Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                    .to_vrf();
                let scaled: GuOutRawGrpDm<Experts, Hidden, Intermediate, Wave, Chips> = device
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
                let mut out: MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips> = DmTensor::new();
                #[unroll]
                for hg in 0..(SuperGroup::SIZE / SwiGluExpGrp::<Wave>::SIZE) {
                    let up_vrf: VrfTensor<
                        f32,
                        Chips,
                        GuCluster<Intermediate>,
                        GuKept<Hidden, Intermediate>,
                        m![
                            Experts % ({ Sgeg<Wave> }),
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
                                .tile::<m![Experts % SuperGroup / ({ Sgeg<Wave> })], 1, m![
                                    Experts % SuperGroup / ({ Sgeg<Wave> }) = 1 # (SuperGroup / ({ Sgeg<Wave> })),
                                    Experts % ({ Sgeg<Wave> }),
                                    Term,
                                    Intermediate % 16 / 8,
                                    Wave / 8,
                                    Intermediate % 8,
                                    Wave % 8
                                ]>(hg)
                                .tile::<m![Term], 1, m![
                                    Experts % SuperGroup / ({ Sgeg<Wave> }) = 1 # (SuperGroup / ({ Sgeg<Wave> })),
                                    Experts % ({ Sgeg<Wave> }),
                                    Term = 1 # 2,
                                    Intermediate % 16 / 8,
                                    Wave / 8,
                                    Intermediate % 8,
                                    Wave % 8
                                ]>(1),
                        )
                        .fetch::<m![
                            Experts % ({ Sgeg<Wave> }),
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>()
                        .collect::<m![
                            Experts % ({ Sgeg<Wave> }),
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
                                .tile::<m![Experts % SuperGroup / ({ Sgeg<Wave> })], 1, m![
                                    Experts % SuperGroup / ({ Sgeg<Wave> }) = 1 # (SuperGroup / ({ Sgeg<Wave> })),
                                    Experts % ({ Sgeg<Wave> }),
                                    Term,
                                    Intermediate % 16 / 8,
                                    Wave / 8,
                                    Intermediate % 8,
                                    Wave % 8
                                ]>(hg)
                                .tile::<m![Term], 1, m![
                                    Experts % SuperGroup / ({ Sgeg<Wave> }) = 1 # (SuperGroup / ({ Sgeg<Wave> })),
                                    Experts % ({ Sgeg<Wave> }),
                                    Term = 1 # 2,
                                    Intermediate % 16 / 8,
                                    Wave / 8,
                                    Intermediate % 8,
                                    Wave % 8
                                ]>(0),
                        )
                        .fetch::<m![
                            Experts % ({ Sgeg<Wave> }),
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>()
                        .collect::<m![
                            Experts % ({ Sgeg<Wave> }),
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Experts % ({ Sgeg<Wave> }),
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8,
                            Wave % 8 / 4
                        ], m![Wave % 4]>()
                        .vector_silu()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul1), &up_vrf)
                        .vector_widen_concat::<m![
                            Experts % ({ Sgeg<Wave> }),
                            Intermediate % 16 / 8,
                            Wave / 8,
                            Intermediate % 8
                        ], m![Wave % 8]>()
                        .vector_final();
                    let out_v = out
                        .view_mut()
                        .tile::<m![Experts % SuperGroup / ({ Sgeg<Wave> })], 1, m![
                            Experts % SuperGroup / ({ Sgeg<Wave> }) = 1 #{!} (SuperGroup / ({ Sgeg<Wave> })),
                            Experts % ({ Sgeg<Wave> }),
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
                            Experts % ({ Sgeg<Wave> }),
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
                out
            };

        let spread_mid_grp = |device: &mut Device,
                              mid: &MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips>|
         -> MidLocalGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
            // SAFETY: `GuKept` and `m![I % Half / 16, 1 # Gp]` name the exact same slices.
            let mid_cl: DmTensorView<
                '_,
                bf16,
                Chips,
                GuCluster<Intermediate>,
                m![Intermediate % ({ Hf<Intermediate> }) / 16, 1 # ({ Gp<Intermediate> })],
                m![Experts % SuperGroup, Wave, Intermediate % 16],
            > = unsafe { mid.view().reshape() };
            let mut raw: DmTensor<
                bf16,
                Chips,
                GuCluster<Intermediate>,
                m![
                    256 / ({ Di16<Intermediate> }),
                    Intermediate % ({ Hf<Intermediate> }) / 16
                ],
                m![Experts % SuperGroup, Wave, Intermediate % 16],
            > = DmTensor::new();
            mid_cl.to_dm_view(&mut device.tdma, raw.view_mut());
            // SAFETY: `256 / Di16 == DownHParts == (H / Dhb4) * (H % Dhb4 / Dhb)`, matching `DownSlices`.
            unsafe { raw.reshape() }
        };

        let exchange_down_grp =
            |device: &mut Device,
             partial: &DownPartialGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
             dst: &mut DownPairGrpDm<Experts, Hidden, Intermediate, Wave, Chips>| {
                // SAFETY: `(H / Dhb4, H % Dhb4 / Dhb) == (H / Half, H % Half / Dhb)` preserves coordinates.
                let split: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    GuCluster<Intermediate>,
                    m![
                        Hidden / ({ Hf<Hidden> }),
                        Hidden % ({ Hf<Hidden> }) / ({ Dhb<Hidden, Intermediate> }),
                        Wave / 8,
                        1 # ({ Di<Intermediate, Wave> })
                    ],
                    m![
                        Experts % SuperGroup,
                        Wave % 8,
                        Hidden % ({ Dhb<Hidden, Intermediate> })
                    ],
                > = unsafe { partial.view().reshape() };
                split.to_dm_view(&mut device.tdma, dst.view_mut());
            };

        let scatter_grp =
            |device: &mut Device,
             slot_out: &mut HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
             s_offs: &HbmTensor<i32, Chips, m![Experts % SuperGroup, Wave]>,
             down_dm: DownOutGrpDm<Experts, Hidden, Intermediate, Wave, Chips>| {
                slot_out
                    .view_mut()
                    .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                    .by_byte_offsets::<m![Experts % SuperGroup, Wave]>(s_offs.view())
                    .from_dm(&mut device.tdma, down_dm);
            };

        let min_waves_val = min_waves_hbm.view().to_spm(&mut device.tdma) as usize;
        let max_waves_val = max_waves_hbm.view().to_spm(&mut device.tdma) as usize;

        if min_waves_val == 1 && max_waves_val == 1 {
            let mut gather_w0 = HbmTensor::<i32, Chips, m![Experts, Wave]>::new();
            // SAFETY: `(Rows / 8, Rows % 8) == (MaxWaves, Wave)`.
            unsafe {
                gather_dm
                    .view()
                    .reshape::<Chips, Cluster, m![Experts # 256], m![{ Mw<Rows, Wave> }, Wave]>()
            }
            .tile::<m![{ Mw<Rows, Wave> }], 1, m![
                { Mw<Rows, Wave> } = 1 # ({ Mw<Rows, Wave> }),
                Wave
            ]>(0)
            .unpad::<m![Wave]>()
            .to_hbm_view(&mut device.tdma, gather_w0.view_mut());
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
            // SAFETY: `Experts` is a multiple of `SuperGroup`.
            let g_waves_grp = unsafe {
                gather_w0
                    .view()
                    .reshape::<Chips, m![Experts / SuperGroup, Experts % SuperGroup, Wave]>()
            };
            // SAFETY: `Experts` is a multiple of `SuperGroup`.
            let s_waves_grp = unsafe {
                scatter_w0
                    .view()
                    .reshape::<Chips, m![Experts / SuperGroup, Experts % SuperGroup, Wave]>()
            };
            // SAFETY: `Experts == (Experts / SuperGroup, Experts % SuperGroup)`.
            let down_scales_hbm: HbmTensorView<
                '_,
                f32,
                Chips,
                m![
                    Hidden / ({ Hf<Hidden> }),
                    Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                    Experts / SuperGroup,
                    Experts % SuperGroup,
                    Hidden % ({ Dob<Hidden, Intermediate> })
                ],
            > = unsafe { down_scales_all.view().reshape() };
            let down_scales_grp_raw: DmTensor<
                f32,
                Chips,
                DownOutCluster<Hidden>,
                m![
                    Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                    Experts % SuperGroup,
                    256 / ({ Dhp<Hidden, Intermediate> }) / SuperGroup / ({ Dogp<Hidden, Intermediate, Wave> }),
                    1 # ({ Dogp<Hidden, Intermediate, Wave> })
                ],
                m![Experts / SuperGroup, Hidden % ({ Dob<Hidden, Intermediate> })],
            > = down_scales_hbm.to_dm(&mut device.tdma);
            // SAFETY: Every `Wave / 8` slice replica holds identical output-block scales.
            let down_scales_grp: DmTensor<
                f32,
                Chips,
                DownOutCluster<Hidden>,
                DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                m![Experts / SuperGroup, Hidden % ({ Dob<Hidden, Intermediate> })],
            > = unsafe { down_scales_grp_raw.reshape() };

            let load_gu_grp =
                |device: &mut Device,
                 grp: usize,
                 dst: &mut GuCodesGrpDm<Experts, Hidden, Intermediate, Chips>| {
                    gu_codes_all
                        .view()
                        .tile::<m![Experts / SuperGroup], 1, m![
                            Experts / SuperGroup = 1 # (Experts / SuperGroup),
                            Intermediate / ({ Hf<Intermediate> }),
                            Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
                            Hidden / 32,
                            Experts % SuperGroup,
                            Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                            Term,
                            Intermediate % 16 / 8,
                            Hidden % 32 / 8,
                            Intermediate % 8,
                            Hidden % 8
                        ]>(grp)
                        .to_dm_view(&mut device.tdma, dst.view_mut());
                };

            let load_down_grp =
                |device: &mut Device,
                 grp: usize,
                 dst: &mut DownCodesGrpDm<Experts, Hidden, Intermediate, Chips>| {
                    down_codes_all
                        .view()
                        .tile::<m![Experts / SuperGroup], 1, m![
                            Experts / SuperGroup = 1 # (Experts / SuperGroup),
                            Intermediate / ({ Hf<Intermediate> }),
                            Hidden / ({ Dhb4<Hidden, Intermediate> }),
                            Hidden % ({ Dhb4<Hidden, Intermediate> }) / ({ Dhb<Hidden, Intermediate> }),
                            Intermediate % ({ Hf<Intermediate> }) / 16,
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                            Intermediate % 16 / 4,
                            Hidden % 8,
                            Intermediate % 4
                        ]>(grp)
                        .to_dm_view(&mut device.tdma, dst.view_mut());
                };

            let stage_g_grp =
                |device: &mut Device,
                 grp: usize,
                 dst: &mut HbmTensor<i32, Chips, m![Experts % SuperGroup, Wave]>| {
                    g_waves_grp
                        .tile::<m![Experts / SuperGroup], 1, m![
                            Experts / SuperGroup = 1 # (Experts / SuperGroup),
                            Experts % SuperGroup,
                            Wave
                        ]>(grp)
                        .to_hbm_view(&mut device.tdma, dst.view_mut());
                };

            let stage_s_grp =
                |device: &mut Device,
                 grp: usize,
                 dst: &mut HbmTensor<i32, Chips, m![Experts % SuperGroup, Wave]>| {
                    s_waves_grp
                        .tile::<m![Experts / SuperGroup], 1, m![
                            Experts / SuperGroup = 1 # (Experts / SuperGroup),
                            Experts % SuperGroup,
                            Wave
                        ]>(grp)
                        .to_hbm_view(&mut device.tdma, dst.view_mut());
                };

            let run_gu_grp =
                |device: &mut Device,
                 gu_codes: &GuCodesGrpDm<Experts, Hidden, Intermediate, Chips>,
                 batch_x_f8: &BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips>|
                 -> GuOutRawGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
                    let x_trf: TrfTensor<
                        f8e4m3,
                        Chips,
                        GuCluster<Intermediate>,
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

            let run_down_grp =
                |device: &mut Device,
                 down_codes: &DownCodesGrpDm<Experts, Hidden, Intermediate, Chips>,
                 mid_local: &MidLocalGrpDm<Experts, Hidden, Intermediate, Wave, Chips>|
                 -> DownPartialGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
                    let mid_trf: TrfTensor<
                        bf16,
                        Chips,
                        GuCluster<Intermediate>,
                        DownSlices<Hidden, Intermediate>,
                        m![Wave % 8],
                        m![Experts % SuperGroup, Wave / 8, Intermediate % 16],
                    > = device
                        .sub
                        .begin(mid_local.view())
                        .fetch::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Intermediate % 16]>()
                        .collect::<m![Wave % 8, Experts % SuperGroup, Wave / 8], m![Intermediate % 16]>()
                        .to_trf();
                    let mut out: DownPartialGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();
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
                            DownPartialKept<Hidden, Intermediate, Wave>,
                            m![
                                Experts % SuperGroup,
                                Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                                Hidden % 8
                            ],
                        >(InterSliceReduceOpF32::Add)
                        .vector_final();
                    Rounded::tail::<
                        _,
                        _,
                        _,
                        _,
                        m![Wave % 8],
                        m![
                            Experts % SuperGroup,
                            Hidden % ({ Dhb<Hidden, Intermediate> }) / 4,
                            Wave % 8
                        ],
                        m![Hidden % 4],
                        _,
                        _,
                    >(down_sums, out.view_mut());
                    out
                };

            let finish_down_grp =
                |device: &mut Device,
                 pair: &DownPairGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
                 grp: usize|
                 -> DownOutGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
                    let scale_vrf: VrfTensor<
                        f32,
                        Chips,
                        DownOutCluster<Hidden>,
                        DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                        m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8,
                            Hidden % 8
                        ],
                    > = device
                        .sub
                        .begin(
                            down_scales_grp
                                .view()
                                .tile::<m![Experts / SuperGroup], 1, m![
                                    Experts / SuperGroup = 1 # (Experts / SuperGroup),
                                    Hidden % ({ Dob<Hidden, Intermediate> })
                                ]>(grp),
                        )
                        .fetch::<m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .collect::<m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .to_vrf();

                    // SAFETY: `I / Half` has size 2, matching `ClusterHalf`.
                    let pair_view: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        DownOutCluster<Hidden>,
                        DownOutGrpSlices<Experts, Hidden, Intermediate, Wave>,
                        m![
                            ClusterHalf,
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> })
                        ],
                    > = unsafe { pair.view().reshape() };

                    let mut out: DownOutGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();
                    device
                        .main
                        .begin(pair_view)
                        .fetch::<m![
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            ClusterHalf
                        ], m![Hidden % 16]>()
                        .fetch_cast::<f32>()
                        .collect::<m![
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            ClusterHalf,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .vector_init()
                        .vector_intra_slice_tag(TagMode::Zero)
                        .vector_narrow_split::<m![
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            ClusterHalf,
                            Hidden % 16 / 8,
                            Hidden % 8 / 4
                        ], m![Hidden % 4]>()
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_vrf)
                        .vector_intra_slice_reduce::<ClusterHalf, m![
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8,
                            Hidden % 8 / 4
                        ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
                        .vector_widen_concat::<m![
                            Wave % 8,
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .vector_final()
                        .cast::<bf16, m![Hidden % 8 # 16]>()
                        .commit_trim::<m![Hidden % 8]>()
                        .commit_view(out.view_mut());
                    out
                };

            let mut gu_a: GuCodesGrpDm<Experts, Hidden, Intermediate, Chips> = DmTensor::new();
            let mut gu_b: GuCodesGrpDm<Experts, Hidden, Intermediate, Chips> = DmTensor::new();
            let mut x_a: GatherXGrpDm<Experts, Hidden, Wave, Chips> = DmTensor::new();
            let mut x_b: GatherXGrpDm<Experts, Hidden, Wave, Chips> = DmTensor::new();
            let mut down_a: DownCodesGrpDm<Experts, Hidden, Intermediate, Chips> = DmTensor::new();
            let mut down_b: DownCodesGrpDm<Experts, Hidden, Intermediate, Chips> = DmTensor::new();
            let mut pair_a: DownPairGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();
            let mut pair_b: DownPairGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();
            let mut g_a = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut g_b = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut s_a = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut s_b = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();

            load_gu_grp(device, 0, &mut gu_a);
            stage_g_grp(device, 0, &mut g_a);
            gather_grp(device, &g_a, &mut x_a);
            load_down_grp(device, 0, &mut down_a);
            stage_s_grp(device, 0, &mut s_a);
            load_gu_grp(device, 1, &mut gu_b);
            stage_g_grp(device, 1, &mut g_b);
            let mut xf8_a: BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();
            let mut xs_a: XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();
            let mut xf8_b: BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();
            let mut xs_b: XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                DmTensor::new();

            quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                device, &x_a, &mut xf8_a, &mut xs_a,
            );
            gather_grp(device, &g_b, &mut x_b);
            let gu_out_0 = run_gu_grp(device, &gu_a, &xf8_a);
            let mid_0 = run_swiglu_scaled_grp(device, &gu_out_0, &xs_a, 0);
            let mid_r_0 = spread_mid_grp(device, &mid_0);
            quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                device, &x_b, &mut xf8_b, &mut xs_b,
            );
            let dp_0 = run_down_grp(device, &down_a, &mid_r_0);
            exchange_down_grp(device, &dp_0, &mut pair_a);

            let num_grps = Experts::SIZE / SuperGroup::SIZE;
            for half in 0..(num_grps / 2 - 1) {
                let grp_b = 2 * half + 1;
                let grp_a_next = 2 * half + 2;
                let grp_b_next = 2 * half + 3;

                stage_g_grp(device, grp_a_next, &mut g_a);
                gather_grp(device, &g_a, &mut x_a);
                load_down_grp(device, grp_b, &mut down_b);
                stage_s_grp(device, grp_b, &mut s_b);
                let gu_out_b = run_gu_grp(device, &gu_b, &xf8_b);
                let mid_b = run_swiglu_scaled_grp(device, &gu_out_b, &xs_b, grp_b);
                let mid_r_b = spread_mid_grp(device, &mid_b);
                let dm_prev = finish_down_grp(device, &pair_a, grp_b - 1);
                scatter_grp(device, &mut slot_out, &s_a, dm_prev);
                load_gu_grp(device, grp_a_next, &mut gu_a);
                let u_a = unpack_x_grp::<Experts, Hidden, Intermediate, Wave, Chips>(device, &x_a);
                quantize_unpacked_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                    device, &u_a, &mut xf8_a, &mut xs_a,
                );
                let dp_b = run_down_grp(device, &down_b, &mid_r_b);
                exchange_down_grp(device, &dp_b, &mut pair_b);

                stage_g_grp(device, grp_b_next, &mut g_b);
                gather_grp(device, &g_b, &mut x_b);
                load_down_grp(device, grp_a_next, &mut down_a);
                stage_s_grp(device, grp_a_next, &mut s_a);
                let gu_out_a = run_gu_grp(device, &gu_a, &xf8_a);
                let mid_a = run_swiglu_scaled_grp(device, &gu_out_a, &xs_a, grp_a_next);
                let mid_r_a = spread_mid_grp(device, &mid_a);
                let dm_prev_b = finish_down_grp(device, &pair_b, grp_b);
                scatter_grp(device, &mut slot_out, &s_b, dm_prev_b);
                load_gu_grp(device, grp_b_next, &mut gu_b);
                let u_b = unpack_x_grp::<Experts, Hidden, Intermediate, Wave, Chips>(device, &x_b);
                quantize_unpacked_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                    device, &u_b, &mut xf8_b, &mut xs_b,
                );
                let dp_a = run_down_grp(device, &down_a, &mid_r_a);
                exchange_down_grp(device, &dp_a, &mut pair_a);
            }

            let last_grp = num_grps - 1;
            load_down_grp(device, last_grp, &mut down_b);
            stage_s_grp(device, last_grp, &mut s_b);
            let gu_out_l = run_gu_grp(device, &gu_b, &xf8_b);
            let mid_l = run_swiglu_scaled_grp(device, &gu_out_l, &xs_b, last_grp);
            let mid_r_l = spread_mid_grp(device, &mid_l);
            let dm_prev_l = finish_down_grp(device, &pair_a, last_grp - 1);
            scatter_grp(device, &mut slot_out, &s_a, dm_prev_l);
            let dp_l = run_down_grp(device, &down_b, &mid_r_l);
            exchange_down_grp(device, &dp_l, &mut pair_b);
            let dm_last = finish_down_grp(device, &pair_b, last_grp);
            scatter_grp(device, &mut slot_out, &s_b, dm_last);
        } else {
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
            type WgDownPartialDm<H, I, W, C> = DmTensor<
                bf16,
                C,
                GuCluster<I>,
                DownPartialKept<H, I, WgBatch<I, W>>,
                m![{ Wgs<I, W> }, ({ Wgb<I, W> }) % 8, H % ({ Dhb<H, I> })],
            >;
            type WgDownPairDm<H, I, W, C> = DmTensor<
                bf16,
                C,
                DownOutCluster<H>,
                DownOutSlices<H, I, WgBatch<I, W>>,
                m![{ Wgs<I, W> }, I / ({ Hf<I> }), ({ Wgb<I, W> }) % 8, H % ({ Dob<H, I> })],
            >;
            type WgDownOutDm<H, I, W, C> = DmTensor<
                bf16,
                C,
                DownOutCluster<H>,
                DownOutSlices<H, I, WgBatch<I, W>>,
                m![{ Wgs<I, W> }, ({ Wgb<I, W> }) % 8, H % ({ Dob<H, I> })],
            >;

            let mut gu_buf: GuCodesDm<Hidden, Intermediate, Chips> = DmTensor::new();
            let mut down_buf: DownCodesDm<Hidden, Intermediate, Chips> = DmTensor::new();
            let mut x_a: GatherXGrpDm<Experts, Hidden, Wave, Chips> = DmTensor::new();
            let mut x_b: GatherXGrpDm<Experts, Hidden, Wave, Chips> = DmTensor::new();
            let mut pair_a: WgDownPairDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
            let mut pair_b: WgDownPairDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
            let mut g_a = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut g_b = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut s_a = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut s_b = HbmTensor::<i32, Chips, m![Experts % SuperGroup, Wave]>::new();
            let mut x_buf: BatchXDm<Hidden, Wave, Chips> = DmTensor::new();
            let mut gu_out_buf: GuOutDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
            let mut dp_buf: DownPartialDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
            let mut pair_buf: DownPairDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
            let mut g_buf = HbmTensor::<i32, Chips, m![Wave]>::new();
            let mut s_buf = HbmTensor::<i32, Chips, m![Wave]>::new();

            let run_gu_wg =
                |device: &mut Device,
                 gu_codes: &GuCodesDm<Hidden, Intermediate, Chips>,
                 batch_x_f8: &BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips>|
                 -> GuOutRawWgDm<Hidden, Intermediate, Wave, Chips> {
                    // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                    let bx_wg: DmTensorView<
                        '_,
                        f8e4m3,
                        Chips,
                        GuCluster<Intermediate>,
                        GuSlices<Hidden, Intermediate>,
                        m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }, Hidden % 32],
                    > = unsafe { batch_x_f8.view().reshape() };
                    let mut out: GuOutRawWgDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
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
                            _,
                        >(device, gu_codes.view(), &x_trf, out_v);
                    }
                    out
                };

            let run_swiglu_scaled_wg =
                |device: &mut Device,
                 gu_out: &GuOutRawWgDm<Hidden, Intermediate, Wave, Chips>,
                 x_scales: &XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips>,
                 e: usize|
                 -> MidGrpDm<Experts, Hidden, Intermediate, Wave, Chips> {
                    // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                    let xs_wg: DmTensorView<
                        '_,
                        f32,
                        Chips,
                        GuCluster<Intermediate>,
                        GuKept<Hidden, Intermediate>,
                        m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }],
                    > = unsafe { x_scales.view().reshape() };
                    let act_vrf: VrfTensor<
                        f32,
                        Chips,
                        GuCluster<Intermediate>,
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
                    let s_e = gu_scales_all_dm.view().tile::<m![Experts], 1, m![
                        Experts = 1 # Experts,
                        Term,
                        Intermediate % 16
                    ]>(e);
                    let s_vrf: VrfTensor<
                        f32,
                        Chips,
                        GuCluster<Intermediate>,
                        GuKept<Hidden, Intermediate>,
                        m![Term, Intermediate % 16 / 8, Intermediate % 8],
                    > = device
                        .sub
                        .begin(s_e)
                        .fetch::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .collect::<m![Term, Intermediate % 16 / 8], m![Intermediate % 8]>()
                        .to_vrf();
                    let scaled: GuOutRawWgDm<Hidden, Intermediate, Wave, Chips> = device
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
                        .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &s_vrf)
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
                        GuCluster<Intermediate>,
                        GuKept<Hidden, Intermediate>,
                        m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }, Intermediate % 16],
                    > = DmTensor::new();
                    for step in 0..WgSteps::<Intermediate, Wave>::SIZE {
                        let up_vrf: VrfTensor<
                            f32,
                            Chips,
                            GuCluster<Intermediate>,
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
                               down_codes: &DownCodesDm<Hidden, Intermediate, Chips>,
                               mid_local: &MidLocalGrpDm<
                Experts,
                Hidden,
                Intermediate,
                Wave,
                Chips,
            >|
             -> WgDownPartialDm<Hidden, Intermediate, Wave, Chips> {
                // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                let mid_wg: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    GuCluster<Intermediate>,
                    DownSlices<Hidden, Intermediate>,
                    m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }, Intermediate % 16],
                > = unsafe { mid_local.view().reshape() };
                let mut out: WgDownPartialDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
                for step in 0..WgSteps::<Intermediate, Wave>::SIZE {
                    let ml_v = mid_wg
                        .clone()
                        .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                            { Wgs<Intermediate, Wave> } = 1 # ({ Wgs<Intermediate, Wave> }),
                            { Wgb<Intermediate, Wave> },
                            Intermediate % 16
                        ]>(step)
                        .unpad::<m![{ Wgb<Intermediate, Wave> }, Intermediate % 16]>();
                    let mid_trf =
                        load_mid_trf::<Hidden, Intermediate, WgBatch<Intermediate, Wave>, Chips>(
                            device, ml_v,
                        );
                    let out_v = out
                        .view_mut()
                        .tile::<m![{ Wgs<Intermediate, Wave> }], 1, m![
                            { Wgs<Intermediate, Wave> } = 1 #{!} ({ Wgs<Intermediate, Wave> }),
                            ({ Wgb<Intermediate, Wave> }) % 8,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ]>(step);
                    contract_down_main::<Hidden, Intermediate, WgBatch<Intermediate, Wave>, Chips, _>(
                        device,
                        down_codes.view(),
                        &mid_trf,
                        out_v,
                    );
                }
                out
            };

            let exchange_down_wg =
                |device: &mut Device,
                 partial: &WgDownPartialDm<Hidden, Intermediate, Wave, Chips>,
                 dst: &mut WgDownPairDm<Hidden, Intermediate, Wave, Chips>| {
                    // SAFETY: `(H / Dhb4, H % Dhb4 / Dhb) == (H / Half, H % Half / Dhb)`.
                    let split: DmTensorView<
                        '_,
                        bf16,
                        Chips,
                        GuCluster<Intermediate>,
                        m![
                            Hidden / ({ Hf<Hidden> }),
                            Hidden % ({ Hf<Hidden> }) / ({ Dhb<Hidden, Intermediate> }),
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            1 # ({ Di<Intermediate, WgBatch<Intermediate, Wave>> })
                        ],
                        m![
                            { Wgs<Intermediate, Wave> },
                            ({ Wgb<Intermediate, Wave> }) % 8,
                            Hidden % ({ Dhb<Hidden, Intermediate> })
                        ],
                    > = unsafe { partial.view().reshape() };
                    split.to_dm_view(&mut device.tdma, dst.view_mut());
                };

            let finish_down_wg = |device: &mut Device,
                                  pair: &WgDownPairDm<Hidden, Intermediate, Wave, Chips>,
                                  scale_vrf: &VrfTensor<
                f32,
                Chips,
                DownOutCluster<Hidden>,
                DownOutSlices<Hidden, Intermediate, WgBatch<Intermediate, Wave>>,
                m![
                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                    Hidden % 16 / 8,
                    Hidden % 8
                ],
            >|
             -> WgDownOutDm<Hidden, Intermediate, Wave, Chips> {
                // SAFETY: `I / Half` has size 2, matching `ClusterHalf`.
                let pair_view: DmTensorView<
                    '_,
                    bf16,
                    Chips,
                    DownOutCluster<Hidden>,
                    DownOutSlices<Hidden, Intermediate, WgBatch<Intermediate, Wave>>,
                    m![
                        { Wgs<Intermediate, Wave> },
                        ClusterHalf,
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> })
                    ],
                > = unsafe { pair.view().reshape() };
                let mut out: WgDownOutDm<Hidden, Intermediate, Wave, Chips> = DmTensor::new();
                device
                    .main
                    .begin(pair_view)
                    .fetch::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                        ClusterHalf
                    ], m![Hidden % 16]>()
                    .fetch_cast::<f32>()
                    .collect::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                        ClusterHalf,
                        Hidden % 16 / 8
                    ], m![Hidden % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_split::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                        ClusterHalf,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>()
                    .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale_vrf)
                    .vector_intra_slice_reduce::<ClusterHalf, m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                        Hidden % 16 / 8,
                        Hidden % 8 / 4
                    ], m![Hidden % 4]>(IntraSliceReduceOpF32::Add)
                    .vector_widen_concat::<m![
                        { Wgs<Intermediate, Wave> },
                        ({ Wgb<Intermediate, Wave> }) % 8,
                        Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                        Hidden % 16 / 8
                    ], m![Hidden % 8]>()
                    .vector_final()
                    .cast::<bf16, m![Hidden % 8 # 16]>()
                    .commit_trim::<m![Hidden % 8]>()
                    .commit_view(out.view_mut());
                out
            };

            let scatter_wg =
                |device: &mut Device,
                 slot_out: &mut HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
                 s_offs: &HbmTensor<i32, Chips, m![Experts % SuperGroup, Wave]>,
                 down_dm: WgDownOutDm<Hidden, Intermediate, Wave, Chips>| {
                    // SAFETY: `(Experts % SuperGroup, Wave) == (WgSteps, WgBatch)`.
                    let s_v: HbmTensorView<
                        '_,
                        i32,
                        Chips,
                        m![{ Wgs<Intermediate, Wave> }, { Wgb<Intermediate, Wave> }],
                    > = unsafe { s_offs.view().reshape() };
                    slot_out
                        .view_mut()
                        .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                        .by_byte_offsets::<m![
                            { Wgs<Intermediate, Wave> },
                            { Wgb<Intermediate, Wave> }
                        ]>(s_v)
                        .from_dm(&mut device.tdma, down_dm);
                };

            for idx in 0..num_active {
                let e = active_experts
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(idx)
                    .to_spm(&mut device.tdma) as usize;
                let mut waves_e_hbm = HbmTensor::<i32, Chips, m![1]>::new();
                waves_hbm
                    .view()
                    .tile::<m![Experts], 1, m![Experts = 1 # Experts, 1 # 2]>(e)
                    .to_hbm_view(&mut device.tdma, waves_e_hbm.view_mut());
                let waves_e_val = waves_e_hbm.view().to_spm(&mut device.tdma) as usize;

                gu_codes_all
                    .view()
                    .tile::<m![Experts / SuperGroup], 1, m![
                        Experts / SuperGroup = 1 # (Experts / SuperGroup),
                        Intermediate / ({ Hf<Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
                        Hidden / 32,
                        Experts % SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(e / SuperGroup::SIZE)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts / SuperGroup = 1 # (Experts / SuperGroup),
                        Intermediate / ({ Hf<Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
                        Hidden / 32,
                        Experts % SuperGroup = 1 # SuperGroup,
                        Intermediate % ({ Gb<Hidden, Intermediate> }) / 16,
                        Term,
                        Intermediate % 16 / 8,
                        Hidden % 32 / 8,
                        Intermediate % 8,
                        Hidden % 8
                    ]>(e % SuperGroup::SIZE)
                    .to_dm_view(&mut device.tdma, gu_buf.view_mut());

                down_codes_all
                    .view()
                    .tile::<m![Experts / SuperGroup], 1, m![
                        Experts / SuperGroup = 1 # (Experts / SuperGroup),
                        Intermediate / ({ Hf<Intermediate> }),
                        Hidden / ({ Dhb4<Hidden, Intermediate> }),
                        Hidden % ({ Dhb4<Hidden, Intermediate> }) / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / 16,
                        Experts % SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % 16 / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(e / SuperGroup::SIZE)
                    .tile::<m![Experts % SuperGroup], 1, m![
                        Experts / SuperGroup = 1 # (Experts / SuperGroup),
                        Intermediate / ({ Hf<Intermediate> }),
                        Hidden / ({ Dhb4<Hidden, Intermediate> }),
                        Hidden % ({ Dhb4<Hidden, Intermediate> }) / ({ Dhb<Hidden, Intermediate> }),
                        Intermediate % ({ Hf<Intermediate> }) / 16,
                        Experts % SuperGroup = 1 # SuperGroup,
                        Hidden % ({ Dhb<Hidden, Intermediate> }) / 8,
                        Intermediate % 16 / 4,
                        Hidden % 8,
                        Intermediate % 4
                    ]>(e % SuperGroup::SIZE)
                    .to_dm_view(&mut device.tdma, down_buf.view_mut());

                let full_grps = waves_e_val / SuperGroup::SIZE;
                if const {
                    MaxWaves::<Rows, Wave>::SIZE >= SuperGroup::SIZE
                        && MaxWaves::<Rows, Wave>::SIZE.is_multiple_of(SuperGroup::SIZE)
                } && full_grps > 0
                {
                    // SAFETY: `Experts * MaxWaves` is a multiple of `SuperGroup`.
                    let g_e_grps = unsafe {
                        gather_all
                            .view()
                            .reshape::<Chips, m![{ Twg<Experts, Rows, Wave> }, SuperGroup, Wave]>()
                    };
                    // SAFETY: `Experts * MaxWaves` is a multiple of `SuperGroup`.
                    let s_e_grps = unsafe {
                        scatter_all
                            .view()
                            .reshape::<Chips, m![{ Twg<Experts, Rows, Wave> }, SuperGroup, Wave]>()
                    };
                    let grps_per_e = MaxWaves::<Rows, Wave>::SIZE / SuperGroup::SIZE;
                    let stage_g_wg = |device: &mut Device,
                                      wg: usize,
                                      dst: &mut HbmTensor<
                        i32,
                        Chips,
                        m![Experts % SuperGroup, Wave],
                    >| {
                        // SAFETY: `SuperGroup` and `Experts % SuperGroup` have identical extent.
                        let dst_s: HbmTensorViewMut<'_, i32, Chips, m![SuperGroup, Wave]> =
                            unsafe { dst.view_mut().reshape() };
                        g_e_grps
                            .tile::<m![{ Twg<Experts, Rows, Wave> }], 1, m![
                                { Twg<Experts, Rows, Wave> } = 1 # ({ Twg<Experts, Rows, Wave> }),
                                SuperGroup,
                                Wave
                            ]>(e * grps_per_e + wg)
                            .to_hbm_view(&mut device.tdma, dst_s);
                    };
                    let stage_s_wg = |device: &mut Device,
                                      wg: usize,
                                      dst: &mut HbmTensor<
                        i32,
                        Chips,
                        m![Experts % SuperGroup, Wave],
                    >| {
                        // SAFETY: `SuperGroup` and `Experts % SuperGroup` have identical extent.
                        let dst_s: HbmTensorViewMut<'_, i32, Chips, m![SuperGroup, Wave]> =
                            unsafe { dst.view_mut().reshape() };
                        s_e_grps
                            .tile::<m![{ Twg<Experts, Rows, Wave> }], 1, m![
                                { Twg<Experts, Rows, Wave> } = 1 # ({ Twg<Experts, Rows, Wave> }),
                                SuperGroup,
                                Wave
                            ]>(e * grps_per_e + wg)
                            .to_hbm_view(&mut device.tdma, dst_s);
                    };

                    let down_scale_e_dm: DmTensor<
                        f32,
                        Chips,
                        DownOutCluster<Hidden>,
                        m![
                            Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                            ({ Wgb<Intermediate, Wave> }) / 8,
                            1 # ({ Dop<Hidden, Intermediate, WgBatch<Intermediate, Wave>> })
                        ],
                        m![Hidden % ({ Dob<Hidden, Intermediate> })],
                    > = self
                        .weights
                        .down_scales
                        .borrow()
                        .view()
                        .tile::<m![Experts], 1, m![
                            Hidden / ({ Hf<Hidden> }),
                            Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                            Experts = 1 # Experts,
                            Hidden % ({ Dob<Hidden, Intermediate> })
                        ]>(e)
                        .to_dm(&mut device.tdma);
                    let down_scale_e_vrf: VrfTensor<
                        f32,
                        Chips,
                        DownOutCluster<Hidden>,
                        DownOutSlices<Hidden, Intermediate, WgBatch<Intermediate, Wave>>,
                        m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8,
                            Hidden % 8
                        ],
                    > = device
                        .sub
                        .begin(down_scale_e_dm.view())
                        .fetch::<m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .collect::<m![
                            Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                            Hidden % 16 / 8
                        ], m![Hidden % 8]>()
                        .to_vrf();

                    let mut xf8_a: BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();
                    let mut xs_a: XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();
                    let mut xf8_b: BatchXF8GrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();
                    let mut xs_b: XScaleKeptGrpDm<Experts, Hidden, Intermediate, Wave, Chips> =
                        DmTensor::new();

                    let wg1 = if full_grps > 1 { 1 } else { 0 };
                    stage_g_wg(device, 0, &mut g_a);
                    gather_grp(device, &g_a, &mut x_a);
                    stage_s_wg(device, 0, &mut s_a);
                    stage_g_wg(device, wg1, &mut g_b);
                    gather_grp(device, &g_b, &mut x_b);

                    quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                        device, &x_a, &mut xf8_a, &mut xs_a,
                    );
                    let gu_out_0 = run_gu_wg(device, &gu_buf, &xf8_a);
                    let mid_0 = run_swiglu_scaled_wg(device, &gu_out_0, &xs_a, e);
                    let mid_r_0 = spread_mid_grp(device, &mid_0);
                    quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                        device, &x_b, &mut xf8_b, &mut xs_b,
                    );
                    let dp_0 = run_down_wg(device, &down_buf, &mid_r_0);
                    exchange_down_wg(device, &dp_0, &mut pair_a);

                    if full_grps == 1 {
                        let dm_0 = finish_down_wg(device, &pair_a, &down_scale_e_vrf);
                        scatter_wg(device, &mut slot_out, &s_a, dm_0);
                    } else {
                        let pairs = (full_grps - 1) / 2;
                        let max_pairs = MaxWaves::<Rows, Wave>::SIZE / SuperGroup::SIZE / 2;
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
                                gather_grp(device, &g_a, &mut x_a);
                                stage_s_wg(device, wg_b, &mut s_b);
                                let gu_out_b = run_gu_wg(device, &gu_buf, &xf8_b);
                                let mid_b = run_swiglu_scaled_wg(device, &gu_out_b, &xs_b, e);
                                let mid_r_b = spread_mid_grp(device, &mid_b);
                                let dm_prev = finish_down_wg(device, &pair_a, &down_scale_e_vrf);
                                quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                                    device, &x_a, &mut xf8_a, &mut xs_a,
                                );
                                scatter_wg(device, &mut slot_out, &s_a, dm_prev);
                                let dp_b = run_down_wg(device, &down_buf, &mid_r_b);
                                exchange_down_wg(device, &dp_b, &mut pair_b);

                                stage_g_wg(device, wg_b_idx, &mut g_b);
                                gather_grp(device, &g_b, &mut x_b);
                                stage_s_wg(device, wg_a_next, &mut s_a);
                                let gu_out_a = run_gu_wg(device, &gu_buf, &xf8_a);
                                let mid_a = run_swiglu_scaled_wg(device, &gu_out_a, &xs_a, e);
                                let mid_r_a = spread_mid_grp(device, &mid_a);
                                let dm_prev_b = finish_down_wg(device, &pair_b, &down_scale_e_vrf);
                                quantize_x_grp_into::<Experts, Hidden, Intermediate, Wave, Chips>(
                                    device, &x_b, &mut xf8_b, &mut xs_b,
                                );
                                scatter_wg(device, &mut slot_out, &s_b, dm_prev_b);
                                let dp_a = run_down_wg(device, &down_buf, &mid_r_a);
                                exchange_down_wg(device, &dp_a, &mut pair_a);
                            }
                        }

                        if full_grps.is_multiple_of(2) {
                            let last_wg = full_grps - 1;
                            stage_s_wg(device, last_wg, &mut s_b);
                            let gu_out_l = run_gu_wg(device, &gu_buf, &xf8_b);
                            let mid_l = run_swiglu_scaled_wg(device, &gu_out_l, &xs_b, e);
                            let mid_r_l = spread_mid_grp(device, &mid_l);
                            let dm_prev_l = finish_down_wg(device, &pair_a, &down_scale_e_vrf);
                            scatter_wg(device, &mut slot_out, &s_a, dm_prev_l);
                            let dp_l = run_down_wg(device, &down_buf, &mid_r_l);
                            exchange_down_wg(device, &dp_l, &mut pair_b);
                            let dm_last = finish_down_wg(device, &pair_b, &down_scale_e_vrf);
                            scatter_wg(device, &mut slot_out, &s_b, dm_last);
                        } else {
                            let dm_last = finish_down_wg(device, &pair_a, &down_scale_e_vrf);
                            scatter_wg(device, &mut slot_out, &s_a, dm_last);
                        }
                    }
                }

                let tail_start = full_grps * SuperGroup::SIZE;
                let tail_waves = waves_e_val - tail_start;
                if tail_waves > 0 {
                    for tw in 0..SuperGroup::SIZE {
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
                            // SAFETY: Both clusters and block replicas hold identical gathered rows.
                            let bx_one: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                GuCluster<Intermediate>,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave, Hidden % 32],
                            > = unsafe { x_buf.view().reshape() };
                            let mut xs_rep: DmTensor<
                                f32,
                                Chips,
                                GuCluster<Intermediate>,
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
                                GuCluster<Intermediate>,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave],
                            > = unsafe { xs_rep.view().reshape() };
                            let x_fac: VrfTensor<
                                f32,
                                Chips,
                                GuCluster<Intermediate>,
                                GuSlices<Hidden, Intermediate>,
                                m![Wave / 8, Wave % 8],
                            > = device
                                .sub
                                .begin(xs_s)
                                .fetch::<m![Wave / 8], m![Wave % 8]>()
                                .collect::<m![Wave / 8], m![Wave % 8]>()
                                .to_vrf();
                            let mut x_f8: BatchXF8Dm<Hidden, Intermediate, Wave, Chips> =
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
                                GuCluster<Intermediate>,
                                GuScaleCopySlices<Hidden, Intermediate>,
                                m![Wave],
                            > = unsafe { xs_rep.view().reshape() };
                            let mut xs_kept: XScaleKeptDm<Hidden, Intermediate, Wave, Chips> =
                                DmTensor::new();
                            xs_flat
                                .slice_tile::<m![{ Gcp<Hidden> }], 1, m![
                                    Intermediate % ({ Hf<Intermediate> }) / ({ Gb<Hidden, Intermediate> }),
                                    { Gcp<Hidden> } = 1 # ({ Gcp<Hidden> })
                                ]>(0)
                                .to_dm_view(&mut device.tdma, xs_kept.view_mut());
                            let x_trf = load_x_f8_trf::<Hidden, Intermediate, Wave, Chips>(
                                device,
                                x_f8.view(),
                            );
                            let s_vrf = load_gu_scale_vrf::<Hidden, Intermediate, Experts, Chips>(
                                device,
                                &gu_scales_all_dm,
                                e,
                            );
                            let a_vrf = load_gu_act_scale_vrf::<Hidden, Intermediate, Wave, Chips>(
                                device,
                                xs_kept.view(),
                            );
                            contract_gu_main::<Hidden, Intermediate, Wave, Chips, _>(
                                device,
                                gu_buf.view(),
                                &x_trf,
                                &s_vrf,
                                &a_vrf,
                                gu_out_buf.view_mut(),
                            );

                            let up_vrf: VrfTensor<
                                f32,
                                Chips,
                                GuCluster<Intermediate>,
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
                            let mid_kept: MidDm<Hidden, Intermediate, Wave, Chips> = device
                                .main
                                .begin(gu_out_buf.view().tile::<m![Term], 1, m![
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

                            // SAFETY: `GuKept` and `m![I % Half / 16, 1 # Gp]` name the exact same slices.
                            let mid_cl: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                GuCluster<Intermediate>,
                                m![Intermediate % ({ Hf<Intermediate> }) / 16, 1 # ({ Gp<Intermediate> })],
                                m![Wave, Intermediate % 16],
                            > = unsafe { mid_kept.view().reshape() };
                            let mut mid_local_raw: DmTensor<
                                bf16,
                                Chips,
                                GuCluster<Intermediate>,
                                m![
                                    256 / ({ Di16<Intermediate> }),
                                    Intermediate % ({ Hf<Intermediate> }) / 16
                                ],
                                m![Wave, Intermediate % 16],
                            > = DmTensor::new();
                            mid_cl.to_dm_view(&mut device.tdma, mid_local_raw.view_mut());
                            // SAFETY: `256 / Di16 == DownHParts`, matching `DownSlices`.
                            let mid_local: MidLocalDm<Hidden, Intermediate, Wave, Chips> =
                                unsafe { mid_local_raw.reshape() };

                            let mid_trf = load_mid_trf::<Hidden, Intermediate, Wave, Chips>(
                                device,
                                mid_local.view(),
                            );
                            contract_down_main::<Hidden, Intermediate, Wave, Chips, _>(
                                device,
                                down_buf.view(),
                                &mid_trf,
                                dp_buf.view_mut(),
                            );

                            // SAFETY: `(H / Dhb4, H % Dhb4 / Dhb) == (H / Half, H % Half / Dhb)` preserves coordinates.
                            let split: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                GuCluster<Intermediate>,
                                m![
                                    Hidden / ({ Hf<Hidden> }),
                                    Hidden % ({ Hf<Hidden> }) / ({ Dhb<Hidden, Intermediate> }),
                                    Wave / 8,
                                    1 # ({ Di<Intermediate, Wave> })
                                ],
                                m![Wave % 8, Hidden % ({ Dhb<Hidden, Intermediate> })],
                            > = unsafe { dp_buf.view().reshape() };
                            split.to_dm_view(&mut device.tdma, pair_buf.view_mut());

                            let down_scale_tail_raw: DmTensor<
                                f32,
                                Chips,
                                DownOutCluster<Hidden>,
                                m![
                                    Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                                    256 / ({ Dhp<Hidden, Intermediate> }) / ({ Dop<Hidden, Intermediate, Wave> }),
                                    1 # ({ Dop<Hidden, Intermediate, Wave> })
                                ],
                                m![Hidden % ({ Dob<Hidden, Intermediate> })],
                            > = down_scales_all
                                .view()
                                .tile::<m![Experts], 1, m![
                                    Hidden / ({ Hf<Hidden> }),
                                    Hidden % ({ Hf<Hidden> }) / ({ Dob<Hidden, Intermediate> }),
                                    Experts = 1 # Experts,
                                    Hidden % ({ Dob<Hidden, Intermediate> })
                                ]>(e)
                                .to_dm(&mut device.tdma);
                            // SAFETY: Every `Wave / 8` slice replica holds identical scales.
                            let down_scale_tail_dm: DmTensor<
                                f32,
                                Chips,
                                DownOutCluster<Hidden>,
                                DownOutSlices<Hidden, Intermediate, Wave>,
                                m![Hidden % ({ Dob<Hidden, Intermediate> })],
                            > = unsafe { down_scale_tail_raw.reshape() };
                            let scale_vrf: VrfTensor<
                                f32,
                                Chips,
                                DownOutCluster<Hidden>,
                                DownOutSlices<Hidden, Intermediate, Wave>,
                                m![
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    Hidden % 16 / 8,
                                    Hidden % 8
                                ],
                            > = device
                                .sub
                                .begin(down_scale_tail_dm.view())
                                .fetch::<m![
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    Hidden % 16 / 8
                                ], m![Hidden % 8]>()
                                .collect::<m![
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    Hidden % 16 / 8
                                ], m![Hidden % 8]>()
                                .to_vrf();
                            // SAFETY: `I / Half` has size 2, matching `ClusterHalf`.
                            let pair_view: DmTensorView<
                                '_,
                                bf16,
                                Chips,
                                DownOutCluster<Hidden>,
                                DownOutSlices<Hidden, Intermediate, Wave>,
                                m![ClusterHalf, Wave % 8, Hidden % ({ Dob<Hidden, Intermediate> })],
                            > = unsafe { pair_buf.view().reshape() };
                            let mut down_dm: DownOutDm<Hidden, Intermediate, Wave, Chips> =
                                DmTensor::new();
                            device
                                .main
                                .begin(pair_view)
                                .fetch::<m![
                                    Wave % 8,
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    ClusterHalf
                                ], m![Hidden % 16]>()
                                .fetch_cast::<f32>()
                                .collect::<m![
                                    Wave % 8,
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    ClusterHalf,
                                    Hidden % 16 / 8
                                ], m![Hidden % 8]>()
                                .vector_init()
                                .vector_intra_slice_tag(TagMode::Zero)
                                .vector_narrow_split::<m![
                                    Wave % 8,
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    ClusterHalf,
                                    Hidden % 16 / 8,
                                    Hidden % 8 / 4
                                ], m![Hidden % 4]>()
                                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale_vrf)
                                .vector_intra_slice_reduce::<ClusterHalf, m![
                                    Wave % 8,
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    Hidden % 16 / 8,
                                    Hidden % 8 / 4
                                ], m![Hidden % 4]>(
                                    IntraSliceReduceOpF32::Add
                                )
                                .vector_widen_concat::<m![
                                    Wave % 8,
                                    Hidden % ({ Dob<Hidden, Intermediate> }) / 16,
                                    Hidden % 16 / 8
                                ], m![Hidden % 8]>()
                                .vector_final()
                                .cast::<bf16, m![Hidden % 8 # 16]>()
                                .commit_trim::<m![Hidden % 8]>()
                                .commit_view(down_dm.view_mut());

                            slot_out
                                .view_mut()
                                .scatter::<m![{ Sc<Rows, TopK> }], m![Hidden]>()
                                .by_byte_offsets::<m![Wave]>(s_buf.view())
                                .from_dm(&mut device.tdma, down_dm);
                        }
                    }
                }
            }
        }

        combine_topk::<Rows, Hidden, TopK, Chips>(device, &slot_out, &routes.weights)
    }
}

impl_plain_env!(
    [
        Rows: AxisName,
        Hidden: AxisName,
        Intermediate: AxisName,
        Experts: AxisName,
        TopK: AxisName,
        Wave: AxisName,
        Chips: M,
        GuCodes,
        GuScales,
        DownCodes,
        DownScales,
        LocalIds,
        RowRanks
    ]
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
    >,
    input = (
        &HbmTensor<bf16, Chips, m![Rows, Hidden]>,
        &Routes<Rows, TopK, Chips>,
    ),
    output = HbmTensor<bf16, Chips, m![Rows, Hidden]>,
    default_method = Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Fp8 }>
    where
        GuCodes: Borrow<HbmTensor<f8e4m3, Chips, GuPackets<Experts, Hidden, Intermediate>>>,
        GuScales: Borrow<HbmTensor<f32, Chips, GuScaleLayout<Experts, Intermediate>>>,
        DownCodes: Borrow<HbmTensor<f8e4m3, Chips, DownPackets<Experts, Hidden, Intermediate>>>,
        DownScales: Borrow<HbmTensor<f32, Chips, DownScaleLayout<Experts, Hidden, Intermediate>>>,
        LocalIds: Borrow<HbmTensor<i32, Chips, m![Experts, 1 # 2]>>,
        RowRanks: Borrow<HbmTensor<i32, Chips, m![Rows, 1 # 2]>>
);

/// Repack `[Chips, E, Term(2), I, H]` FP8 E4M3 weights into [`GuPackets`] in parallel.
pub fn pack_gate_up_fp8<E: AxisName, H: AxisName, I: AxisName, Chips: M>(
    src: &[f8e4m3],
) -> HostTensor<f8e4m3, m![{ Chips }, { GuPackets<E, H, I> }]> {
    let total = Chips::SIZE * E::SIZE * 2 * I::SIZE * H::SIZE;
    assert_eq!(src.len(), total);
    let grp_sz = SuperGroup::SIZE;
    assert!(E::SIZE.is_multiple_of(grp_sz));
    let half_i = Half::<I>::SIZE;
    let gu_block = GuBlock::<H, I>::SIZE;
    let gu_blocks = half_i / gu_block;
    let h32s = H::SIZE / 32;
    let sub_i16s = gu_block / 16;
    let exp_elems = 2 * I::SIZE * H::SIZE;
    let grp_elems = grp_sz * exp_elems;
    let total_grps = Chips::SIZE * (E::SIZE / grp_sz);
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_grp: usize| {
        for (local, grp_dst) in dst_slice.chunks_exact_mut(grp_elems).enumerate() {
            let g_grp = start_grp + local;
            let grp_base_exp = g_grp * grp_sz;
            let mut out = 0usize;
            for cl_i in 0..2 {
                for blk_i in 0..gu_blocks {
                    for h32 in 0..h32s {
                        for ge in 0..grp_sz {
                            let src_base = (grp_base_exp + ge) * exp_elems;
                            for sub_i16 in 0..sub_i16s {
                                for term in 0..2 {
                                    for i16_8 in 0..2 {
                                        for h8_blk in 0..4 {
                                            for i8 in 0..8 {
                                                let i = cl_i * half_i
                                                    + blk_i * gu_block
                                                    + sub_i16 * 16
                                                    + i16_8 * 8
                                                    + i8;
                                                let h = h32 * 32 + h8_blk * 8;
                                                let s =
                                                    src_base + (term * I::SIZE + i) * H::SIZE + h;
                                                grp_dst[out..out + 8]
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

    if total >= (2 << 20) && total_grps >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_grps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * grp_elems).enumerate() {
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
    let half_i = Half::<I>::SIZE;
    let i16s = half_i / 16;
    let mut dst = Vec::with_capacity(total);
    for chip in 0..Chips::SIZE {
        for cl_i in 0..2 {
            for i16 in 0..i16s {
                let i_base = cl_i * half_i + i16 * 16;
                for e in 0..E::SIZE {
                    let base = (chip * E::SIZE + e) * 2 * I::SIZE;
                    for term in 0..2 {
                        let s = base + term * I::SIZE + i_base;
                        dst.extend_from_slice(&src[s..s + 16]);
                    }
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
    let grp_sz = SuperGroup::SIZE;
    assert!(E::SIZE.is_multiple_of(grp_sz));
    let half_i = Half::<I>::SIZE;
    let i16s = DownI16::<I>::SIZE;
    let h_parts = DownHParts::<I>::SIZE;
    let h_block = DownHBlock::<H, I>::SIZE;
    let h8_blks = h_block / 8;
    let exp_elems = H::SIZE * I::SIZE;
    let grp_elems = grp_sz * exp_elems;
    let total_grps = Chips::SIZE * (E::SIZE / grp_sz);
    let mut dst = vec![f8e4m3::from_f32(0.0); total];

    let pack_range = |dst_slice: &mut [f8e4m3], start_grp: usize| {
        for (local, grp_dst) in dst_slice.chunks_exact_mut(grp_elems).enumerate() {
            let g_grp = start_grp + local;
            let grp_base_exp = g_grp * grp_sz;
            let mut out = 0usize;
            for cl_i in 0..2 {
                for h_blk in 0..h_parts {
                    for i16 in 0..i16s {
                        for ge in 0..grp_sz {
                            let src_base = (grp_base_exp + ge) * exp_elems;
                            for h8_blk in 0..h8_blks {
                                for i4 in 0..4 {
                                    for h8 in 0..8 {
                                        let h = h_blk * h_block + h8_blk * 8 + h8;
                                        let i = cl_i * half_i + i16 * 16 + i4 * 4;
                                        let s = src_base + h * I::SIZE + i;
                                        grp_dst[out..out + 4].copy_from_slice(&src[s..s + 4]);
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

    if total >= (2 << 20) && total_grps >= 8 {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let per = total_grps.div_ceil(threads);
        std::thread::scope(|scope| {
            for (t, slice) in dst.chunks_mut(per * grp_elems).enumerate() {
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
    let half_h = Half::<H>::SIZE;
    let out_block = DownOutBlock::<H, I>::SIZE;
    let out_parts = DownOutParts::<H, I>::SIZE;
    let mut dst = Vec::with_capacity(total);
    for chip in 0..Chips::SIZE {
        for cl_h in 0..2 {
            for blk in 0..out_parts {
                let h_base = cl_h * half_h + blk * out_block;
                for e in 0..E::SIZE {
                    let s = (chip * E::SIZE + e) * H::SIZE + h_base;
                    dst.extend_from_slice(&src[s..s + out_block]);
                }
            }
        }
    }
    HostTensor::from_vec(dst)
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

    let ranks_1: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, 1 # 2]> =
        row_ranks.to_dm(&mut device.tdma);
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

    let idx_1: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Rows, TopK, 1 # 2]> =
        indices.to_dm(&mut device.tdma);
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
    let ids_vrf: VrfTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 8]> = device
        .sub
        .begin(ids_vec.view())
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

    let mut active_dm: DmTensor<i32, Chips, Cluster, m![1 # 256], m![Experts, 1 # 2]> =
        DmTensor::new();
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

fn copy_dm_span<D: MaterializableScalar, Chips: M, Experts: AxisName, Axis: M + Count, Inner: M>(
    device: &mut Device,
    src: &DmTensorView<'_, D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    dst: &mut DmTensor<D, Chips, Cluster, m![Experts # 256], m![{ Axis }, { Inner }]>,
    mut src_off: usize,
    mut dst_off: usize,
    mut rem: usize,
) {
    macro_rules! exact {
        ($axis:literal, $k:literal) => {
            if const { Axis::SIZE == $axis } && rem == $k {
                copy_dm_pow2::<D, Chips, Experts, Axis, Inner, $k>(
                    device, src, dst, src_off, dst_off,
                );
                return;
            }
        };
    }
    exact!(512, 511);
    exact!(256, 255);
    exact!(256, 254);
    exact!(128, 127);
    exact!(128, 126);
    exact!(64, 63);
    exact!(64, 62);
    exact!(64, 60);
    exact!(64, 56);
    exact!(64, 48);
    exact!(32, 31);
    exact!(32, 30);
    exact!(32, 28);
    exact!(32, 24);
    macro_rules! step {
        ($k:literal) => {
            if const { Axis::SIZE >= $k } && rem >= $k {
                copy_dm_pow2::<D, Chips, Experts, Axis, Inner, $k>(
                    device, src, dst, src_off, dst_off,
                );
                src_off += $k;
                dst_off += $k;
                rem -= $k;
            }
        };
    }
    step!(256);
    step!(128);
    step!(64);
    step!(32);
    step!(16);
    step!(8);
    step!(4);
    step!(2);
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
    let raw_sh_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
        .sub
        .begin(raw_sh.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .to_vrf();
    let mut sh: ExpertPacked<i32, Experts, Rows, Chips> = device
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
            Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &raw_sh_vrf),
        )
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    let mut val: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(keys.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![Rows % 8]>()
        .commit();

    fn butterfly_step<Rows: AxisName, Experts: AxisName, Chips: M, const STEP: usize>(
        device: &mut Device,
        val: ExpertPacked<i32, Experts, Rows, Chips>,
        sh: ExpertPacked<i32, Experts, Rows, Chips>,
        keep_sh: bool,
    ) -> (
        ExpertPacked<i32, Experts, Rows, Chips>,
        ExpertPacked<i32, Experts, Rows, Chips>,
    ) {
        if const { STEP >= Rows::SIZE } {
            return (val, sh);
        }
        let bit: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(sh.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, STEP as i32)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let val_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(val.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let move_val: ExpertPacked<i32, Experts, Rows, Chips> = device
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
                Branched::imm(MATCHED, -1).rf(NOT_MATCHED, &val_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let stay_val: ExpertPacked<i32, Experts, Rows, Chips> = device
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
                Branched::imm(NOT_MATCHED, -1).rf(MATCHED, &val_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let moved_val = shift_packed::<Rows, Experts, Chips, STEP>(device, &move_val, -1, true);
        let mv_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(moved_val.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let next_val: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(stay_val.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpI32::Max, &mv_vrf)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();

        if !keep_sh {
            return (next_val, sh);
        }
        let sh_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(sh.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let move_sh: ExpertPacked<i32, Experts, Rows, Chips> = device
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
                Branched::imm(MATCHED, 0).rf(NOT_MATCHED, &sh_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let stay_sh: ExpertPacked<i32, Experts, Rows, Chips> = device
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
                Branched::imm(NOT_MATCHED, 0).rf(MATCHED, &sh_vrf),
            )
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        let moved_sh = shift_packed::<Rows, Experts, Chips, STEP>(device, &move_sh, 0, true);
        let ms_vrf: ExpertPackedOp<i32, Experts, Rows, Chips> = device
            .sub
            .begin(moved_sh.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .to_vrf();
        let next_sh: ExpertPacked<i32, Experts, Rows, Chips> = device
            .main
            .begin(stay_sh.view())
            .fetch::<m![Rows / 8], m![Rows % 8]>()
            .collect::<m![Rows / 8], m![Rows % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitOr, &ms_vrf)
            .vector_final()
            .commit_trim::<m![Rows % 8]>()
            .commit();
        (next_val, next_sh)
    }

    (val, sh) = butterfly_step::<Rows, Experts, Chips, 1>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 2>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 4>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 8>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 16>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 32>(device, val, sh, true);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 64>(device, val, sh, Rows::SIZE > 128);
    (val, sh) = butterfly_step::<Rows, Experts, Chips, 128>(device, val, sh, Rows::SIZE > 256);
    (val, _) = butterfly_step::<Rows, Experts, Chips, 256>(device, val, sh, false);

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

    let gather_dm: ExpertPacked<i32, Experts, Rows, Chips> = device
        .main
        .begin(src_row.view())
        .fetch::<m![Rows / 8], m![Rows % 8]>()
        .collect::<m![Rows / 8], m![Rows % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, row_bytes)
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

    (gather_dm, scatter_dm, waves_pair)
}

fn combine_topk<Rows: AxisName, Hidden: AxisName, TopK: AxisName, Chips: M>(
    device: &mut Device,
    slot_out: &HbmTensor<bf16, Chips, m![{ Sc<Rows, TopK> }, Hidden]>,
    weights: &HbmTensor<f32, Chips, m![Rows, TopK, 1 # 2]>,
) -> HbmTensor<bf16, Chips, m![Rows, Hidden]> {
    type CombineCluster = m![CombineRows / 16];
    type CombineSlices<H> = m![CombineRows % 16, H / ({ Fc<H> })];
    // SAFETY: `PaddedBlocks * CombineRows * TopK == SlotCap::SIZE`.
    let slots = unsafe {
        slot_out
            .view()
            .reshape::<Chips, m![{ Pb<Rows> }, CombineRows, TopK, Hidden]>()
    };
    let live_blocks = Rows::SIZE / CombineRows::SIZE;
    // SAFETY: `Rows` is a multiple of `CombineRows`.
    let w_blocks = unsafe {
        weights
            .view()
            .reshape::<Chips, m![Rows / CombineRows, CombineRows, TopK, 1 # 2]>()
    };
    let mut output = HbmTensor::<bf16, Chips, m![Rows, Hidden]>::new();
    let w_all_dm: DmTensor<
        f32,
        Chips,
        CombineCluster,
        m![CombineRows % 16, 16],
        m![Rows / CombineRows, TopK, 1 # 2],
    > = w_blocks.to_dm(&mut device.tdma);
    // SAFETY: Every feature slice holds the same row weights.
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

    if const { Rows::SIZE / CombineRows::SIZE >= 2 && (Rows::SIZE / CombineRows::SIZE).is_multiple_of(2) }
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
