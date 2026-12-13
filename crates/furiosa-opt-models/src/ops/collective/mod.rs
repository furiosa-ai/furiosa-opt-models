//! Collectives over the chips of a placement: chip-local vectors summed with a canonical FP32
//! reduction tree, every chip's part gathered onto every chip, or each chip's columns exchanged
//! for another chip's rows.

use std::marker::PhantomData;

use crate::schedule::algebra::{Context, Mapping, Method, Quant, Transfer};
use crate::specialize::{SLICES, collective};
use crate::{
    Module, Op,
    tensor::{
        live::Live,
        parallel::{Parallel, Part, Shard},
        scalar::Value,
    },
};
pub use alltoall::AllToAll;
pub use ep4::{
    ExchangedFp8, ExchangedInt8, ExchangedScale, GlobalRows, O4, PeerExchange, SlotCombine,
    TokenDispatch,
};
use furiosa_opt_std::prelude::*;
pub use gather::{
    AllGather, GatherLinear, GatherLinearPair, GatheredKeptDm, InTiles, Pieces, Tile as GatherTile,
    TileRows, Tiled, Whole,
};
pub(crate) use scatter::ShardPair;
pub use scatter::{
    Canonical, LinearScatter, LinearScatterNorm, LinearScatterRms, LocalRemote,
    LocalRemoteQuarters, ReduceScatter, ReduceScatterNorm, ReduceScatterRms,
};
pub use tp2::{
    PairI8, PairScale, Tp2PairCombineReduce, Tp2PairDispatch, exchange_pair_i8, quantize_scaled_fp8,
};

mod alltoall;
pub mod ep4;
mod gather;
pub mod prefix;
mod scatter;
pub mod tp2;

/// Payload size at which cross-chip transfers switch from TDMA to PDMA over PCIe (2 MiB).
pub(crate) const PCIE_THRESHOLD: usize = 2 * 1024 * 1024;

/// Five-level HBM hardware placement of a cross-chip collective tensor.
pub struct CollectiveMap<Chips, Rows, Width>(PhantomData<(Chips, Rows, Width)>);

impl<Chips: M, Rows: AxisName, Width: AxisName> Mapping for CollectiveMap<Chips, Rows, Width> {
    type Sequence = m![1];
    type Chip = Chips;
    type Cluster = m![1];
    type Slice = m![1];
    type InSlice = m![Rows, Width];
}

const _: () = {
    assert!(matches!(transfer(PCIE_THRESHOLD - 1), Transfer::Tdma));
    assert!(matches!(transfer(PCIE_THRESHOLD), Transfer::Pdma));
    assert!(matches!(context(PCIE_THRESHOLD - 1), Context::Tdma));
    assert!(matches!(context(PCIE_THRESHOLD), Context::Pdma));
};

/// Sum chip-local vectors in a fixed pairwise f32 order and apply RMS norm in one DM pass.
#[derive(DeviceSend)]
pub struct AllReduceSmallNorm<
    P,
    Width: AxisName,
    const EPSILON: usize,
    Chips: M = m![1],
    W = crate::tensor::form::Weight<m![Width], Chips, HbmTensor<bf16, Chips, m![Width]>>,
> {
    pub weight: W,
    _placement: PhantomData<(P, Width, Chips)>,
}

impl<P, Width: AxisName, const EPSILON: usize, Chips: M, W>
    AllReduceSmallNorm<P, Width, EPSILON, Chips, W>
{
    pub fn new(weight: W) -> Self {
        Self {
            weight,
            _placement: PhantomData,
        }
    }
}

impl<R: AxisName, Width: AxisName, const EPSILON: usize, T>
    Op<HbmTensor<bf16, ChipMap<2>, m![R, Width]>>
    for AllReduceSmallNorm<
        Parallel<2>,
        Width,
        EPSILON,
        ChipMap<2>,
        crate::tensor::form::Weight<m![Width], ChipMap<2>, T>,
    >
where
    T: core::borrow::Borrow<HbmTensor<bf16, ChipMap<2>, m![Width]>>,
{
    type Output = HbmTensor<bf16, ChipMap<2>, m![R, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<2>, m![R, Width]>,
    ) -> Self::Output {
        use crate::ops::linear::rows::grouped::{
            QuarterWidth, SmallHalfR, SmallQuarterDm, SmallQuarterParts, SmallQuarterSlices,
            SmallRowSlots,
        };
        use crate::ops::normalization::{
            Lanes, Lines as NormLines, Root, Scale, Squares, TilePart, TileParts,
        };
        use crate::ops::vector::Zip;
        if const {
            R::SIZE >= 16
                && R::SIZE.is_multiple_of(2)
                && (R::SIZE / 2) <= SmallRowSlots::SIZE
                && Width::SIZE.is_multiple_of(4 * 256)
                && QuarterWidth::<Width>::SIZE * 4 + 1024 <= crate::specialize::VRF
        } {
            type Qw<W> = Symbol<QuarterWidth<W>>;
            type QuarterLanes<W> = Lanes<
                m![W % ({ Qw<W> }) / 8],
                m![W % 8],
                m![W % ({ Qw<W> }) / 8, W % 8 / 4 % 2],
                m![W % 4],
            >;
            let local: SmallQuarterDm<bf16, R, Width, ChipMap<2>> = input.to_dm(&mut device.tdma);
            let remote: SmallQuarterDm<bf16, R, Width, ChipMap<2>> = local
                .chip_shuffle([1, 0])
                .to_dm::<m![Width % ({ Qw<Width> })]>(&mut device.tdma);
            let weight: VrfTensor<
                f32,
                ChipMap<2>,
                SmallHalfR<R>,
                SmallQuarterSlices<R, Width>,
                m![Width % ({ Qw<Width> }) / 8, Width % 8],
            > = device
                .sub
                .begin(
                    self.weight
                        .tensor()
                        .to_dm::<
                            SmallHalfR<R>,
                            SmallQuarterSlices<R, Width>,
                            m![Width % ({ Qw<Width> })],
                        >(&mut device.tdma)
                        .view(),
                )
                .fetch::<m![Width % ({ Qw<Width> }) / 16], m![Width % 16]>()
                .fetch_cast::<f32>()
                .collect::<m![Width % ({ Qw<Width> }) / 8], m![Width % 8]>()
                .to_vrf();
            let summed: SmallQuarterDm<bf16, R, Width, ChipMap<2>> = device
                .main
                .begin_interleaved::<Two, _, _, _, _, _>(local.view(), remote.view())
                .fetch::<m![Width % ({ Qw<Width> }) / 8, Two], m![Width % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![Width % ({ Qw<Width> }) / 8, Two], m![Width % 8]>()
                .vector_init()
                .vector_zip::<
                    Two,
                    m![Width % ({ Qw<Width> }) / 8],
                    m![Width % ({ Qw<Width> }) / 8, Width % 8 / 4 % 2],
                    m![Width % 4],
                >(FpBinaryOp::AddF)
                .vector_final()
                .cast::<bf16, m![Width % 8 # 16]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
            let mean: DmTensor<
                f32,
                ChipMap<2>,
                SmallHalfR<R>,
                m![R % (R / 2) # SmallRowSlots, SmallQuarterParts],
                m![1 # 8],
            > = Squares::<
                QuarterLanes<Width>,
                Width,
                m![1],
                m![Width / ({ Qw<Width> })],
                EPSILON,
            >::of(&mut device.main, summed.view())
            .vector_inter_slice_reduce::<
                m![R % (R / 2) # SmallRowSlots, SmallQuarterParts],
                m![1],
            >(InterSliceReduceOpF32::Add)
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
            let mean: DmTensor<
                f32,
                ChipMap<2>,
                SmallHalfR<R>,
                SmallQuarterSlices<R, Width>,
                m![1 # 8],
            > = unsafe { mean.reshape() };
            let inverse =
                Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
                    .to_vrf::<m![1 # 8]>();
            let normalized: SmallQuarterDm<bf16, R, Width, ChipMap<2>> =
                Scale::<QuarterLanes<Width>>::of(
                    &mut device.main,
                    summed.view(),
                    &inverse,
                    &weight,
                )
                .commit();
            return normalized.to_hbm(&mut device.tdma);
        }
        type HalfR<R> = m![R / (R / 2)];
        type SmallSlices<R, W> = m![
            R % (R / 2) # ({ Symbol<NormLines<W, 1>> }),
            W / (W / ({ Symbol<TileParts<W, 1>> }))
        ];
        type TileLanes<W> = Lanes<
            m![{ TilePart<W, 1> } / 8],
            m![W % 8],
            m![{ TilePart<W, 1> } / 8, W % 8 / 4 % 2],
            m![W % 4],
        >;
        const {
            assert!(
                R::SIZE >= 2
                    && R::SIZE.is_multiple_of(2)
                    && (R::SIZE / 2) <= NormLines::<Width, 1>::SIZE
            );
        }
        let local: DmTensor<bf16, ChipMap<2>, HalfR<R>, SmallSlices<R, Width>, TilePart<Width, 1>> =
            input.to_dm(&mut device.tdma);
        let remote: DmTensor<
            bf16,
            ChipMap<2>,
            HalfR<R>,
            SmallSlices<R, Width>,
            TilePart<Width, 1>,
        > = local
            .chip_shuffle([1, 0])
            .to_dm::<TilePart<Width, 1>>(&mut device.tdma);
        let weight: VrfTensor<
            f32,
            ChipMap<2>,
            HalfR<R>,
            SmallSlices<R, Width>,
            m![{ TilePart<Width, 1> } / 8, Width % 8],
        > = device
            .sub
            .begin(
                self.weight
                    .tensor()
                    .to_dm::<HalfR<R>, SmallSlices<R, Width>, TilePart<Width, 1>>(&mut device.tdma)
                    .view(),
            )
            .fetch::<m![{ TilePart<Width, 1> } / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ TilePart<Width, 1> } / 8], m![Width % 8]>()
            .to_vrf();
        let summed: DmTensor<bf16, ChipMap<2>, HalfR<R>, SmallSlices<R, Width>, TilePart<Width, 1>> =
            device
                .main
                .begin_interleaved::<Two, _, _, _, _, _>(local.view(), remote.view())
                .fetch::<m![{ TilePart<Width, 1> } / 8, Two], m![Width % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ TilePart<Width, 1> } / 8, Two], m![Width % 8]>()
                .vector_init()
                .vector_zip::<
                    Two,
                    m![{ TilePart<Width, 1> } / 8],
                    m![{ TilePart<Width, 1> } / 8, Width % 8 / 4 % 2],
                    m![Width % 4],
                >(FpBinaryOp::AddF)
                .vector_final()
                .cast::<bf16, m![Width % 8 # 16]>()
                .commit_trim::<m![Width % 8]>()
                .commit();
        let mean: DmTensor<
            f32,
            ChipMap<2>,
            HalfR<R>,
            m![
                R % (R / 2) # ({ Symbol<NormLines<Width, 1>> }),
                { Symbol<TileParts<Width, 1>> }
            ],
            m![1 # 8],
        > = Squares::<
            TileLanes<Width>,
            Width,
            m![1],
            m![Width / (Width / ({ Symbol<TileParts<Width, 1>> }))],
            EPSILON,
        >::of(&mut device.main, summed.view())
        .vector_inter_slice_reduce::<
            m![R % (R / 2) # ({ Symbol<NormLines<Width, 1>> }), { Symbol<TileParts<Width, 1>> }],
            m![1],
        >(InterSliceReduceOpF32::Add)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
        let mean: DmTensor<f32, ChipMap<2>, HalfR<R>, SmallSlices<R, Width>, m![1 # 8]> =
            unsafe { mean.reshape() };
        let inverse = Root::<m![1], m![1 # 8]>::of(&mut device.sub, mean.view(), |square| square)
            .to_vrf::<m![1 # 8]>();
        let normalized: DmTensor<
            bf16,
            ChipMap<2>,
            HalfR<R>,
            SmallSlices<R, Width>,
            TilePart<Width, 1>,
        > = Scale::<TileLanes<Width>>::of(&mut device.main, summed.view(), &inverse, &weight)
            .commit();
        normalized.to_hbm(&mut device.tdma)
    }
}

/// Sum chip-local vectors in a fixed pairwise f32 order and replicate the result on every chip.
#[derive(DeviceSend)]
pub struct AllReduce<P>(PhantomData<P>);

impl<P> Default for AllReduce<P> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<P, I> !Op<I> for AllReduce<P> {}

impl<D: Scalar, W: AxisName, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<HbmTensor<D, m![1], m![W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllReduce<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![W]>, PlainEnvArg, &mut ()> for AllReduce<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![W]>,
    ) -> HbmTensor<D, m![1], m![W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// One chip's rows are already the sum.
impl<
    D: Scalar,
    R: AxisName,
    W: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, m![1], m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllReduce<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, R::SIZE * W::SIZE * D::BITS / 8);
        }
        input
    }
}

impl<D: Scalar, R: AxisName, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<HbmTensor<D, m![1], m![R, W]>, PlainEnvArg, &mut ()> for AllReduce<Parallel<1>>
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, m![1], m![R, W]>,
    ) -> HbmTensor<D, m![1], m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// One chip's rows of a launch are already the sum.
impl<X, R, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<Live<X, R>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()> for AllReduce<Parallel<1>>
{
    type Output = Live<X, R>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Live<X, R>,
    ) -> Self::Output {
        const {
            let _ = resolve_transfer(CONTEXT, TRANSFER, 0);
        }
        input
    }
}

impl<X, R, PlainEnvArg: crate::schedule::algebra::PlainEnv>
    crate::Module<Live<X, R>, PlainEnvArg, &mut ()> for AllReduce<Parallel<1>>
{
    type Output = Live<X, R>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: Live<X, R>,
    ) -> Live<X, R> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: OutputScalar,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, ChipMap<N>, m![W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
            let _ = resolve_transfer(CONTEXT, TRANSFER, W::SIZE * D::BITS / 8);
        }
        self.reduce_doubling::<D, W>(device, input)
    }
}

impl<D: OutputScalar, W: AxisName, PlainEnvArg: crate::schedule::algebra::PlainEnv, const N: usize>
    crate::Module<HbmTensor<D, ChipMap<N>, m![W]>, PlainEnvArg, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![W]>,
    ) -> HbmTensor<D, ChipMap<N>, m![W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Every row summed over the chips as the vector sum is: FP32 pairwise rounds, then one narrowing.
impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<HbmTensor<D, ChipMap<N>, m![R, W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        const {
            assert!(W::SIZE > 0 && W::SIZE.is_multiple_of(512) && W::SIZE <= 32768);
            let _ = resolve_transfer(CONTEXT, TRANSFER, Flat::<R, W>::SIZE * D::BITS / 8);
        }
        // SAFETY: flattening `[R, W]` preserves contiguous row-major element order in HBM.
        let flat = unsafe { input.reshape::<ChipMap<N>, m![{ Symbol<Flat<R, W>> }]>() };
        let reduced = if const {
            N == 2 && Passes::<Flat<R, W>>::SIZE == 1 && Flat::<R, W>::SIZE.is_multiple_of(1024)
        } {
            self.reduce_pair_hbm::<D, Flat<R, W>>(device, flat)
        } else if const {
            N >= 2 && Flat::<R, W>::SIZE <= 40_960 && Flat::<R, W>::SIZE.is_multiple_of(512)
        } {
            self.reduce_allgather_direct::<D, Flat<R, W>>(device, flat)
        } else if const {
            N >= 2 && Flat::<R, W>::SIZE >= N * 4096 && Flat::<R, W>::SIZE.is_multiple_of(N * 512)
        } {
            self.reduce_scattered::<D, Flat<R, W>, CONTEXT, TRANSFER>(device, flat)
        } else {
            self.reduce_doubling::<D, Flat<R, W>>(device, flat)
        };
        // SAFETY: inverse of the row-major flattening above.
        unsafe { reduced.reshape() }
    }
}

impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<HbmTensor<D, ChipMap<N>, m![R, W]>, PlainEnvArg, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![R, W]>,
    ) -> HbmTensor<D, ChipMap<N>, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Time: AxisName,
    Rec: crate::ops::attention::full::paged::Records,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (
            HbmTensor<D, ChipMap<N>, m![R, W]>,
            &crate::ops::attention::full::paged::Items<
                KvHeads,
                G,
                Head,
                Waves,
                ChipMap<N>,
                Time,
                Rec,
            >,
        ),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (input, items): (
            HbmTensor<D, ChipMap<N>, m![R, W]>,
            &crate::ops::attention::full::paged::Items<
                KvHeads,
                G,
                Head,
                Waves,
                ChipMap<N>,
                Time,
                Rec,
            >,
        ),
    ) -> Self::Output {
        Module::forward(self, device, method, state, (input, items.rows()))
    }
}

impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    KvHeads: AxisName,
    G: AxisName,
    Head: AxisName,
    Waves: AxisName,
    Time: AxisName,
    Rec: crate::ops::attention::full::paged::Records,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
>
    crate::Module<
        (
            HbmTensor<D, ChipMap<N>, m![R, W]>,
            &crate::ops::attention::full::paged::Items<
                KvHeads,
                G,
                Head,
                Waves,
                ChipMap<N>,
                Time,
                Rec,
            >,
        ),
        PlainEnvArg,
        &mut (),
    > for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (
            HbmTensor<D, ChipMap<N>, m![R, W]>,
            &crate::ops::attention::full::paged::Items<
                KvHeads,
                G,
                Head,
                Waves,
                ChipMap<N>,
                Time,
                Rec,
            >,
        ),
    ) -> HbmTensor<D, ChipMap<N>, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}
#[derive(Clone, Debug)]
struct PrefixRows<const P: usize>;

impl<const P: usize> AxisName for PrefixRows<P> {
    const NAME: Ident = Ident::new("CollectivePrefixRows");
    const SIZE: usize = P;
}

impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        (HbmTensor<D, ChipMap<N>, m![R, W]>, &Value<ChipMap<N>>),
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        state: &mut (),
        (input, count): (HbmTensor<D, ChipMap<N>, m![R, W]>, &Value<ChipMap<N>>),
    ) -> Self::Output {
        let live = count.extent::<m![R]>();
        if const { R::SIZE > 4 && R::SIZE.is_multiple_of(4) } && live <= 4 {
            self.reduce_prefix::<D, R, W, 4, CONTEXT, TRANSFER, QUANT>(device, method, input)
        } else if const { R::SIZE > 8 && R::SIZE.is_multiple_of(8) } && live <= 8 {
            self.reduce_prefix::<D, R, W, 8, CONTEXT, TRANSFER, QUANT>(device, method, input)
        } else if const { R::SIZE > 16 && R::SIZE.is_multiple_of(16) } && live <= 16 {
            self.reduce_prefix::<D, R, W, 16, CONTEXT, TRANSFER, QUANT>(device, method, input)
        } else if const { R::SIZE > 64 && R::SIZE.is_multiple_of(64) } && live <= 64 {
            self.reduce_prefix::<D, R, W, 64, CONTEXT, TRANSFER, QUANT>(device, method, input)
        } else if const { R::SIZE > 128 && R::SIZE.is_multiple_of(128) } && live <= 128 {
            self.reduce_prefix::<D, R, W, 128, CONTEXT, TRANSFER, QUANT>(device, method, input)
        } else {
            Module::forward(self, device, method, state, input)
        }
    }
}

impl<
    D: OutputScalar,
    R: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<(HbmTensor<D, ChipMap<N>, m![R, W]>, &Value<ChipMap<N>>), PlainEnvArg, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![R, W]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: (HbmTensor<D, ChipMap<N>, m![R, W]>, &Value<ChipMap<N>>),
    ) -> HbmTensor<D, ChipMap<N>, m![R, W]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<D: OutputScalar, R: AxisName, W: AxisName, const N: usize, Env>
    Module<crate::tensor::live::Small<HbmTensor<D, ChipMap<N>, m![R, W]>>, Env, &mut ()>
    for AllReduce<Parallel<N>>
{
    type Output = crate::tensor::live::Small<HbmTensor<D, ChipMap<N>, m![R, W]>>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        input: Self::Output,
    ) -> Self::Output {
        crate::tensor::live::Small(Module::forward(self, device, (), &mut (), input.0))
    }
}

impl<const N: usize> AllReduce<Parallel<N>> {
    fn reduce_prefix<
        D: OutputScalar,
        R: AxisName,
        W: AxisName,
        const P: usize,
        const CONTEXT: Context,
        const TRANSFER: Transfer,
        const QUANT: Quant,
    >(
        &self,
        device: &mut Device,
        method: Method<CONTEXT, TRANSFER, QUANT>,
        mut input: HbmTensor<D, ChipMap<N>, m![R, W]>,
    ) -> HbmTensor<D, ChipMap<N>, m![R, W]> {
        type Pr<const P: usize> = Symbol<PrefixRows<P>>;
        // SAFETY: aliasing outer `R` as `P # R` and then compact `P` views the first `P` rows without copying.
        let src_pad: HbmTensor<D, ChipMap<N>, m![{ Pr<P> } # R, W]> =
            unsafe { input.view().alias() };
        let slice: HbmTensor<D, ChipMap<N>, m![{ Pr<P> }, W]> = unsafe { src_pad.view().alias() };
        let reduced = Module::forward(self, device, method, &mut (), slice);
        // SAFETY: padded outer `R` targets the first `P` contiguous rows in place.
        let dst = unsafe {
            input
                .view_mut()
                .reshape::<ChipMap<N>, m![{ Pr<P> } # R, W]>()
        };
        reduced.view().to_hbm_view(&mut device.tdma, dst);
        input
    }

    /// Each chip's partner in each round: round `r` pairs the chips whose indices differ in bit
    /// `r`. The first `rounds(N)` of the `N` rows are the rounds.
    const fn partners() -> [[usize; N]; N] {
        let mut partners = [[0; N]; N];
        let (mut round, mut mask) = (0, 1);
        while mask < N {
            let mut chip = 0;
            while chip < N {
                partners[round][chip] = chip ^ mask;
                chip += 1;
            }
            (round, mask) = (round + 1, mask * 2);
        }
        partners
    }

    /// Where each chip finds, in each round, the partial of the pair's chip whose round bit is
    /// `high`: its own (0) or its partner's (1).
    const fn selections(high: bool) -> [[usize; N]; N] {
        let mut selections = [[0; N]; N];
        let (mut round, mut mask) = (0, 1);
        while mask < N {
            let mut chip = 0;
            while chip < N {
                selections[round][chip] = if (chip & mask != 0) == high { 0 } else { 1 };
                chip += 1;
            }
            (round, mask) = (round + 1, mask * 2);
        }
        selections
    }

    fn reduce_pair_hbm<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        type P<F> = Symbol<Passes<F>>;
        let windows = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ P<F> }, { Win<F> }]>()
        };
        let mut output: HbmTensor<D, ChipMap<N>, m![F]> = HbmTensor::new();
        #[unroll]
        for pass in 0..Passes::<F>::SIZE {
            let local: Local<D, ChipMap<N>, F> = windows
                .tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 # ({ P<F> }), { Win<F> }]>(pass)
                .to_dm(&mut device.tdma);
            let remote: Local<D, ChipMap<N>, F> = local
                .chip_shuffle(const { Self::partners() }[0])
                .to_dm::<m![{ Win<F> } % ({ C<F> })]>(&mut device.tdma);
            let summed = D::sum_pair::<ChipMap<N>, F>(device, &local, &remote);
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<ChipMap<N>, m![{ P<F> }, { Win<F> }]>()
            };
            summed.view().to_hbm_view(
                &mut device.tdma,
                target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(pass),
            );
        }
        output
    }

    /// All-gather the full tensor in one collective round, then sum all `N` chip copies in FP32.
    fn reduce_allgather_direct<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        let mut gathered: HbmTensor<D, Broadcast<N>, m![{ Symbol<Shard<N>> }, F]> =
            HbmTensor::new();
        input
            .view()
            .to_hbm_view(&mut device.tdma, gathered.view_mut());
        // SAFETY: `Broadcast<N>` replicates all `N` chip copies on every chip; re-tagging the chip
        // axis as `O<N>` sums the identical `N` copies on every chip in canonical FP32 order.
        let owned: HbmTensor<D, m![{ O<N> }], m![{ Symbol<Shard<N>> }, F]> =
            unsafe { gathered.reshape() };
        ReduceScatter::<Parallel<N>>::default().reduce_gathered::<D, F>(device, owned)
    }
    /// Reduce-scatter in wire dtype `D`, sum shards in canonical FP32 order, then all-gather.
    fn reduce_scattered<
        D: OutputScalar,
        F: AxisName,
        const CONTEXT: Context,
        const TRANSFER: Transfer,
    >(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        let use_pdma = const {
            matches!(
                resolve_transfer(CONTEXT, TRANSFER, F::SIZE * D::BITS / 8),
                Transfer::Pdma
            )
        };
        // SAFETY: `F` splits into `N` equal contiguous shards, one per destination chip.
        let parts = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, { Symbol<Part<F, N>> }]>()
        };
        let mut gathered: HbmTensor<
            D,
            m![{ O<N> }],
            m![{ Symbol<Shard<N>> }, { Symbol<Part<F, N>> }],
        > = HbmTensor::new();
        if use_pdma {
            parts.to_hbm_view(&mut device.pdma, gathered.view_mut());
        } else {
            parts.to_hbm_view(&mut device.tdma, gathered.view_mut());
        }
        let reduced = ReduceScatter::<Parallel<N>>::default()
            .reduce_gathered::<D, Part<F, N>>(device, gathered);
        let mut output: HbmTensor<
            D,
            Broadcast<N>,
            m![{ Symbol<Shard<N>> }, { Symbol<Part<F, N>> }],
        > = HbmTensor::new();
        if use_pdma {
            reduced
                .view()
                .to_hbm_view(&mut device.pdma, output.view_mut());
        } else {
            reduced
                .view()
                .to_hbm_view(&mut device.tdma, output.view_mut());
        }
        // SAFETY: every chip holds all `N` reduced shards in chip order, matching flat `F`.
        unsafe { output.reshape::<ChipMap<N>, m![F]>() }
    }

    /// Reduce a flat tensor window by window with 256-byte-aligned bursts and FP32 VRF sums.
    fn reduce_doubling<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        input: HbmTensor<D, ChipMap<N>, m![F]>,
    ) -> HbmTensor<D, ChipMap<N>, m![F]> {
        type P<F> = Symbol<Passes<F>>;
        // SAFETY: `Passes * Window == F::SIZE` splits the flat tensor into equal contiguous passes.
        let windows = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ P<F> }, { Win<F> }]>()
        };
        let mut output: HbmTensor<D, ChipMap<N>, m![F]> = HbmTensor::new();
        #[unroll]
        for pass in 0..Passes::<F>::SIZE {
            let tile: Local<D, ChipMap<N>, F> = windows
                .tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 # ({ P<F> }), { Win<F> }]>(pass)
                .to_dm(&mut device.tdma);
            let reduced = self.reduce_window::<D, F>(device, tile);
            // SAFETY: as for the input windows.
            let target = unsafe {
                output
                    .view_mut()
                    .reshape::<ChipMap<N>, m![{ P<F> }, { Win<F> }]>()
            };
            reduced.view().to_hbm_view(
                &mut device.tdma,
                target.tile::<m![{ P<F> }], 1, m![{ P<F> } = 1 #{!} ({ P<F> }), { Win<F> }]>(pass),
            );
        }
        output
    }

    /// Widen one DM window to FP32, run every pairwise reduction round, and narrow back to `D`.
    fn reduce_window<D: OutputScalar, F: AxisName>(
        &self,
        device: &mut Device,
        tile: Local<D, ChipMap<N>, F>,
    ) -> Local<D, ChipMap<N>, F> {
        let mut sum = widen::<D, ChipMap<N>, F>(device, tile);
        #[unroll]
        for round in 0..const { collective::rounds(N) } {
            sum = self.reduce::<F>(device, sum, round);
        }
        D::narrow::<ChipMap<N>, F>(device, sum)
    }

    /// The pairwise sums of round `round`.
    fn reduce<F: AxisName>(
        &self,
        device: &mut Device,
        input: Local<f32, ChipMap<N>, F>,
        round: usize,
    ) -> Local<f32, ChipMap<N>, F> {
        let exchanged = input
            .chip_shuffle(const { Self::partners() }[round])
            .to_dm::<m![{ Win<F> } % ({ C<F> })]>(&mut device.tdma);
        let mut pair: DmTensor<
            f32,
            ChipMap<N>,
            LocalClusters<F>,
            LocalSlices<F>,
            m![Two, { Win<F> } % ({ C<F> })],
        > = DmTensor::new();
        input.view().to_dm_view(
            &mut device.tdma,
            pair.view_mut()
                .tile::<m![Two], 1, m![Two = 1 #{!} 2, { Win<F> } % ({ C<F> })]>(0),
        );
        exchanged.view().to_dm_view(
            &mut device.tdma,
            pair.view_mut()
                .tile::<m![Two], 1, m![Two = 1 #{!} 2, { Win<F> } % ({ C<F> })]>(1),
        );
        let low = pair
            .chip_slice::<m![Two], m![{ Win<F> } % ({ C<F> })]>(
                const { Self::selections(false) }[round],
            )
            .to_dm::<m![{ Win<F> } % ({ C<F> })]>(&mut device.tdma);
        let high = pair
            .chip_slice::<m![Two], m![{ Win<F> } % ({ C<F> })]>(
                const { Self::selections(true) }[round],
            )
            .to_dm::<m![{ Win<F> } % ({ C<F> })]>(&mut device.tdma);
        // Both partners use low + high, including when NaN operand order matters.
        add_local::<ChipMap<N>, F>(device, low, high)
    }
}

/// The chips whose parts make up the rows, as an axis of the rows.
#[derive(Clone, Debug)]
pub struct Owners<const N: usize>;

impl<const N: usize> AxisName for Owners<N> {
    const NAME: Ident = Ident::new("Owners");
    const SIZE: usize = N;
}

type O<const N: usize> = Symbol<Owners<N>>;

/// Every row's part of the columns on each chip exchanged for every column of the chip's part of
/// the rows: chip `t` receives rows `t * S..` of each chip's columns, the columns in chip order.
#[derive(DeviceSend)]
pub struct Exchange<P, Strategy = Whole>(PhantomData<(P, Strategy)>);

impl<P, Strategy> Default for Exchange<P, Strategy> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<'x, D: MaterializableScalar, S: AxisName, W: AxisName, const N: usize>
    Op<&'x Rows<D, N, Pieces<S, N>, Part<W, N>>> for Exchange<Parallel<N>>
{
    type Output = Rows<D, N, S, W>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Rows<D, N, Pieces<S, N>, Part<W, N>>,
    ) -> Self::Output {
        type L<W, const N: usize> = Symbol<Part<W, N>>;
        // SAFETY: the rows are the parts in chip order, each its rows in order.
        let rows = unsafe {
            input
                .view()
                .reshape::<ChipMap<N>, m![{ O<N> }, S, { L<W, N> }]>()
        };
        let mut output: HbmTensor<D, m![{ O<N> }], m![S, { Symbol<Shard<N>> }, { L<W, N> }]> =
            HbmTensor::new();
        rows.to_hbm_view(&mut device.tdma, output.view_mut());
        // SAFETY: chip `t` holds part `t` of the rows, its columns the parts in chip order.
        unsafe { output.reshape() }
    }
}

impl<const N: usize> Exchange<Parallel<N>> {
    /// Exchange one whole, statically described set of parts into caller-owned storage.
    /// Views can name compact root windows inside larger allocations. Their row stride must
    /// describe the actual parts; cropping a capacity-strided tensor does not compact its rows.
    pub fn write<D: MaterializableScalar, S: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
        input: RowsView<'_, D, N, Pieces<S, N>, Part<W, N>>,
        output: HbmTensorViewMut<'_, D, ChipMap<N>, m![S, W]>,
    ) {
        type L<W, const N: usize> = Symbol<Part<W, N>>;
        // SAFETY: the rows are the parts in chip order, each its rows in order.
        let rows = unsafe { input.reshape::<ChipMap<N>, m![{ O<N> }, S, { L<W, N> }]>() };
        // SAFETY: chip `t` holds part `t` of the rows, its columns the parts in chip order.
        let target =
            unsafe { output.reshape::<m![{ O<N> }], m![S, { Symbol<Shard<N>> }, { L<W, N> }]>() };
        rows.to_hbm_view(&mut device.tdma, target);
    }
}

axes![Two = 2];

/// Contiguous row-major flattening of `[R, W]`.
#[derive(Clone, Debug)]
struct Flat<R, W>(PhantomData<(R, W)>);

impl<R: AxisName, W: AxisName> AxisName for Flat<R, W> {
    const NAME: Ident = Ident::new("Flat");
    const SIZE: usize = R::SIZE * W::SIZE;
}

/// Contiguous elements one slice owns per reduction pass (`128..=1024`, multiple of `128`).
#[derive(Clone, Debug)]
pub(crate) struct Chunk<F>(PhantomData<F>);

impl<F: AxisName> AxisName for Chunk<F> {
    const NAME: Ident = Ident::new("Chunk");
    const SIZE: usize = plan(F::SIZE).1;
}

/// Elements one cluster owns per reduction pass (`lanes * chunk`).
#[derive(Clone, Debug)]
pub(crate) struct ClusterSpan<F>(PhantomData<F>);

impl<F: AxisName> AxisName for ClusterSpan<F> {
    const NAME: Ident = Ident::new("ClusterSpan");
    const SIZE: usize = plan(F::SIZE).0 * plan(F::SIZE).1;
}

/// Elements reduced across both clusters in one pass (`2 * lanes * chunk`).
#[derive(Clone, Debug)]
pub(crate) struct Window<F>(PhantomData<F>);

impl<F: AxisName> AxisName for Window<F> {
    const NAME: Ident = Ident::new("Window");
    const SIZE: usize = 2 * ClusterSpan::<F>::SIZE;
}

/// Contiguous passes covering `F`.
#[derive(Clone, Debug)]
struct Passes<F>(PhantomData<F>);

impl<F: AxisName> AxisName for Passes<F> {
    const NAME: Ident = Ident::new("Passes");
    const SIZE: usize = F::SIZE / Window::<F>::SIZE;
}

axes![LocalPair = 2];

/// Floating-point storage supported by the chip sum.
pub(crate) trait OutputScalar: MaterializableScalar + FetchCast<f32> {
    /// Convert the completed f32 reduction to its output element type.
    fn narrow<Chips: M, F: AxisName>(
        device: &mut Device,
        input: Local<f32, Chips, F>,
    ) -> Local<Self, Chips, F>;

    /// Sum two reduction windows in FP32 and round directly to `Self` in one vector pass.
    fn sum_pair<Chips: M, F: AxisName>(
        device: &mut Device,
        low: &Local<Self, Chips, F>,
        high: &Local<Self, Chips, F>,
    ) -> Local<Self, Chips, F>;

    /// Sum `N` gathered shards per slice in FP32 and convert back to `Self` in one pass.
    fn sum_shards<Chips: M, F: AxisName, const N: usize>(
        device: &mut Device,
        shards: DmTensor<
            Self,
            Chips,
            LocalClusters<F>,
            LocalSlices<F>,
            m![{ Symbol<Shard<N>> }, { Win<F> } % ({ C<F> })],
        >,
    ) -> Local<Self, Chips, F>;
}

impl OutputScalar for f32 {
    fn narrow<Chips: M, F: AxisName>(
        _: &mut Device,
        input: Local<f32, Chips, F>,
    ) -> Local<Self, Chips, F> {
        input
    }

    fn sum_pair<Chips: M, F: AxisName>(
        device: &mut Device,
        low: &Local<Self, Chips, F>,
        high: &Local<Self, Chips, F>,
    ) -> Local<Self, Chips, F> {
        device
            .main
            .begin_interleaved::<LocalPair, _, _, _, _, _>(low.view(), high.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8, LocalPair], m![{ Win<F> } % 8]>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8, LocalPair], m![{ Win<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<LocalPair, m![{ Win<F> } % ({ C<F> }) / 8]>()
            .vector_narrow_split::<m![{ Win<F> } % ({ C<F> }) / 4], m![{ Win<F> } % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Win<F> } % 8]>()
            .commit()
    }
    fn sum_shards<Chips: M, F: AxisName, const N: usize>(
        device: &mut Device,
        shards: DmTensor<
            Self,
            Chips,
            LocalClusters<F>,
            LocalSlices<F>,
            m![{ Symbol<Shard<N>> }, { Win<F> } % ({ C<F> })],
        >,
    ) -> Local<Self, Chips, F> {
        device
            .main
            .begin(shards.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }], m![{ Win<F> } % 8]>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }], m![{ Win<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }, { Win<F> } % 8 / 4],
                m![{ Win<F> } % 4],
            >()
            .vector_intra_slice_reduce::<
                Shard<N>,
                m![{ Win<F> } % ({ C<F> }) / 8, { Win<F> } % 8 / 4],
                m![{ Win<F> } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Win<F> } % 8]>()
            .commit()
    }
}

impl OutputScalar for bf16 {
    fn narrow<Chips: M, F: AxisName>(
        device: &mut Device,
        input: Local<f32, Chips, F>,
    ) -> Local<Self, Chips, F> {
        device
            .main
            .begin(input.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .cast::<bf16, m![{ Win<F> } % 8 # 16]>()
            .commit_trim::<m![{ Win<F> } % 8]>()
            .commit()
    }

    fn sum_pair<Chips: M, F: AxisName>(
        device: &mut Device,
        low: &Local<Self, Chips, F>,
        high: &Local<Self, Chips, F>,
    ) -> Local<Self, Chips, F> {
        device
            .main
            .begin_interleaved::<LocalPair, _, _, _, _, _>(low.view(), high.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8, LocalPair], m![{ Win<F> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8, LocalPair], m![{ Win<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<LocalPair, m![{ Win<F> } % ({ C<F> }) / 8]>()
            .vector_narrow_split::<m![{ Win<F> } % ({ C<F> }) / 4], m![{ Win<F> } % 4]>()
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Win<F> } % 8 # 16]>()
            .commit_trim::<m![{ Win<F> } % 8]>()
            .commit()
    }
    fn sum_shards<Chips: M, F: AxisName, const N: usize>(
        device: &mut Device,
        shards: DmTensor<
            Self,
            Chips,
            LocalClusters<F>,
            LocalSlices<F>,
            m![{ Symbol<Shard<N>> }, { Win<F> } % ({ C<F> })],
        >,
    ) -> Local<Self, Chips, F> {
        device
            .main
            .begin(shards.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }], m![{ Win<F> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }], m![{ Win<F> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![{ Win<F> } % ({ C<F> }) / 8, { Symbol<Shard<N>> }, { Win<F> } % 8 / 4],
                m![{ Win<F> } % 4],
            >()
            .vector_intra_slice_reduce::<
                Shard<N>,
                m![{ Win<F> } % ({ C<F> }) / 8, { Win<F> } % 8 / 4],
                m![{ Win<F> } % 4],
            >(IntraSliceReduceOpF32::Add)
            .vector_widen_concat::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .vector_final()
            .cast::<bf16, m![{ Win<F> } % 8 # 16]>()
            .commit_trim::<m![{ Win<F> } % 8]>()
            .commit()
    }
}

type Win<F> = Symbol<Window<F>>;
type CS<F> = Symbol<ClusterSpan<F>>;
type C<F> = Symbol<Chunk<F>>;

type ChipMap<const N: usize> = m![{ Symbol<Shard<N>> }];
type Rows<D, const N: usize, R, W> = HbmTensor<D, ChipMap<N>, m![R, W]>;
type RowsView<'a, D, const N: usize, R, W> = HbmTensorView<'a, D, ChipMap<N>, m![R, W]>;
type LocalClusters<F> = m![{ Win<F> } / ({ CS<F> })];
type LocalSlices<F> = m![{ Win<F> } % ({ CS<F> }) / ({ C<F> }) # 256];
type Local<D, Chips, F> =
    DmTensor<D, Chips, LocalClusters<F>, LocalSlices<F>, m![{ Win<F> } % ({ C<F> })]>;

const _: () = {
    let widths = [512, 1024, 2048, 2560, 4096, 5120, 7168];
    let rows = [1, 32, 128, 256];
    let mut wi = 0;
    while wi < widths.len() {
        let mut ri = 0;
        while ri < rows.len() {
            let flat = widths[wi] * rows[ri];
            let (lanes, chunk) = plan(flat);
            assert!(lanes >= 1 && lanes <= SLICES && SLICES.is_multiple_of(lanes));
            assert!(chunk >= 128 && chunk <= 1024 && chunk.is_multiple_of(128));
            assert!(flat.is_multiple_of(2 * lanes * chunk));
            ri += 1;
        }
        wi += 1;
    }
};

/// Choose `(lanes_per_cluster, chunk_elements)` across both clusters for `flat % 512 == 0`
/// (`chunk % 128 == 0`, `<= 1024` so FP32 VRF stays `<= 4 KiB` and HBM bursts stay 256-B aligned).
const fn plan(flat: usize) -> (usize, usize) {
    assert!(flat > 0 && flat.is_multiple_of(512));
    const BASE: usize = 128;
    const MAX_UNITS: usize = 8;
    let per_cluster = (flat / BASE) / 2;
    let (mut best_passes, mut best_lanes, mut best_chunk) = (usize::MAX, 0, 0);
    // Restrict lanes to powers of two dividing SLICES so `[pe=4, dmn=2, slice=32]` factorizes cleanly.
    let mut lanes = SLICES;
    while lanes >= 1 {
        if per_cluster.is_multiple_of(lanes) {
            let rem = per_cluster / lanes;
            let mut units = if rem < MAX_UNITS { rem } else { MAX_UNITS };
            while !rem.is_multiple_of(units) {
                units -= 1;
            }
            let passes = rem / units;
            let chunk = units * BASE;
            if passes < best_passes
                || (passes == best_passes && lanes > best_lanes)
                || (passes == best_passes && lanes == best_lanes && chunk > best_chunk)
            {
                best_passes = passes;
                best_lanes = lanes;
                best_chunk = chunk;
            }
        }
        lanes /= 2;
    }
    (best_lanes, best_chunk)
}

/// Widen a contiguous reduction window to FP32.
fn widen<D: OutputScalar, Chips: M, F: AxisName>(
    device: &mut Device,
    input: Local<D, Chips, F>,
) -> Local<f32, Chips, F> {
    device
        .main
        .begin(input.view())
        .fetch::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
        .commit_trim::<m![{ Win<F> } % 8]>()
        .commit()
}

/// Add two FP32 reduction windows in exact `low + high` IEEE754 order.
fn add_local<Chips: M, F: AxisName>(
    device: &mut Device,
    low: Local<f32, Chips, F>,
    high: Local<f32, Chips, F>,
) -> Local<f32, Chips, F> {
    let high: VrfTensor<f32, Chips, LocalClusters<F>, LocalSlices<F>, m![{ Win<F> } % ({ C<F> })]> =
        device
            .sub
            .begin(high.view())
            .fetch::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .collect::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
            .to_vrf();
    device
        .main
        .begin(low.view())
        .fetch::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
        .collect::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Win<F> } % ({ C<F> }) / 4], m![{ Win<F> } % 4]>()
        .vector_fp_binary(FpBinaryOp::AddF, &high)
        .vector_widen_concat::<m![{ Win<F> } % ({ C<F> }) / 8], m![{ Win<F> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ Win<F> } % 8]>()
        .commit()
}

pub(crate) const fn transfer(payload_bytes: usize) -> Transfer {
    if payload_bytes < PCIE_THRESHOLD {
        Transfer::Tdma
    } else {
        Transfer::Pdma
    }
}

pub(crate) const fn context(payload_bytes: usize) -> Context {
    transfer(payload_bytes).context()
}

/// Validates collective `(context, transfer)` and resolves `Transfer::Noop` to the default
/// threshold path (`PCIE_THRESHOLD`) on `Main` or the matching DMA engine on `Tdma`/`Pdma`.
pub(crate) const fn resolve_transfer(
    context: Context,
    transfer: Transfer,
    payload_bytes: usize,
) -> Transfer {
    match transfer {
        Transfer::Tdma => {
            assert!(
                matches!(context, Context::Tdma | Context::Main | Context::Sub),
                "Transfer::Tdma collective requires Context::Tdma, Context::Main, or Context::Sub"
            );
            Transfer::Tdma
        }
        Transfer::Pdma => {
            assert!(
                matches!(context, Context::Pdma | Context::Main | Context::Sub),
                "Transfer::Pdma collective requires Context::Pdma, Context::Main, or Context::Sub"
            );
            Transfer::Pdma
        }
        Transfer::Noop | Transfer::Hbm | Transfer::Switch => match context {
            Context::Tdma => Transfer::Tdma,
            Context::Pdma => Transfer::Pdma,
            Context::Main | Context::Sub => self::transfer(payload_bytes),
        },
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::tensor::{axis, scalar::Value};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::{HbmBuffer, launch};
    use std::iter;

    axes![Hidden = 5120, Attended = 7168, Width = 7168, Narrow = 512];

    #[derive(Clone, Debug)]
    pub(crate) struct Part4<const ROWS: usize>;

    impl<const ROWS: usize> AxisName for Part4<ROWS> {
        const NAME: Ident = Ident::new("Shard");
        const SIZE: usize = ROWS;
    }

    /// A chip's part of the rows.
    pub(crate) type Small = Part4<1024>;
    type Local = Part<Attended, 4>;

    pub(super) type Chips = m![{ Symbol<Shard<4>> }];
    pub(super) type Input<C, W> =
        HbmTensor<bf16, Chips, m![{ Symbol<Pieces<C, 4>> }, { Symbol<Part<W, 4>> }]>;
    pub(super) type Output<C, W> = HbmTensor<bf16, Chips, m![C, W]>;
    type SourceRoots<A, B, E, W> = (Input<A, W>, Input<B, W>, Input<E, W>);
    type DestinationRoots<A, B, E, W> = (Output<A, W>, Output<B, W>, Output<E, W>);

    /// Element `(row, column)` of the rows of every chip: a value each neighbor differs in.
    pub(crate) fn value(row: usize, column: usize) -> bf16 {
        bf16::from_f32(f32::from(
            u16::try_from((row * 131 + column * 17) % 251).unwrap(),
        ))
    }

    #[device(chip = 2)]
    fn sum2(
        device: &mut Device,
        input: HbmTensor<f32, ChipMap<2>, m![Hidden]>,
    ) -> HbmTensor<f32, ChipMap<2>, m![Hidden]> {
        Module::forward(
            &AllReduce::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            input,
        )
    }

    #[device(chip = 4)]
    fn sum4(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<4>, m![Hidden]>,
    ) -> HbmTensor<bf16, ChipMap<4>, m![Hidden]> {
        Module::forward(
            &AllReduce::<Parallel<4>>::default(),
            device,
            (),
            &mut (),
            input,
        )
    }

    /// `AllReduce` honors `Method` transfer/context dispatch across `Tdma`, `Pdma`, `Main`, and `()`.
    #[test]
    fn all_reduce_honors_method_transfer_and_context() {
        assert_eq!(
            resolve_transfer(Context::Tdma, Transfer::Tdma, PCIE_THRESHOLD),
            Transfer::Tdma
        );
        assert_eq!(
            resolve_transfer(Context::Pdma, Transfer::Pdma, 64),
            Transfer::Pdma
        );
        assert_eq!(
            resolve_transfer(Context::Main, Transfer::Noop, PCIE_THRESHOLD - 1),
            Transfer::Tdma
        );
        assert_eq!(
            resolve_transfer(Context::Main, Transfer::Noop, PCIE_THRESHOLD),
            Transfer::Pdma
        );

        let _check: fn(
            &mut Device,
            HbmTensor<bf16, ChipMap<4>, m![Small, Width]>,
        ) -> HbmTensor<bf16, ChipMap<4>, m![Small, Width]> = |device, x| {
            let op = AllReduce::<Parallel<4>>::default();
            let x = Module::forward(
                &op,
                device,
                Method::<{ Context::Tdma }, { Transfer::Tdma }>,
                &mut (),
                x,
            );
            let x = Module::forward(
                &op,
                device,
                Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                &mut (),
                x,
            );
            let x = Module::forward(
                &op,
                device,
                Method::<{ Context::Main }, { Transfer::Pdma }>,
                &mut (),
                x,
            );
            Module::forward(&op, device, (), &mut (), x)
        };
    }

    #[tokio::test(flavor = "current_thread")]
    async fn sums_two_chips() {
        let mut device = crate::tests::open(sum2.topology());
        let values: Vec<_> = (0_u16..2)
            .flat_map(|chip| {
                (0..Hidden::SIZE).map(move |i| {
                    f32::from(u16::try_from(i % 101).unwrap()) / 8.0 + f32::from(chip)
                })
            })
            .collect();
        let expected: Vec<_> = values[..Hidden::SIZE]
            .iter()
            .zip(&values[Hidden::SIZE..])
            .map(|(low, high)| (low + high).to_bits())
            .collect();
        let input = HostTensor::<f32, m![{ Symbol<Shard<2>> }, Hidden]>::from_vec(values)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(sum2, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<2>> }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for chip in output.chunks_exact(Hidden::SIZE) {
            assert_eq!(
                chip.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
                expected
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn rounds_after_sum() {
        let mut device = crate::tests::open(sum4.topology());
        let input = HostTensor::<bf16, m![{ Symbol<Shard<4>> }, Hidden]>::from_vec(
            [256.0_f32, 1.0, -256.0, 1.0]
                .into_iter()
                .flat_map(|value| iter::repeat_n(bf16::from_f32(value), Hidden::SIZE)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let output = launch(sum4, (&mut device, input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        assert!(output.iter().all(|value| *value == bf16::from_f32(2.0)));
    }

    #[device(chip = 4)]
    fn exchange_small(
        device: &mut Device,
        input: &Rows<bf16, 4, Pieces<Small, 4>, Local>,
    ) -> Rows<bf16, 4, Small, Attended> {
        Op::forward(&Exchange::<Parallel<4>>::default(), device, input)
    }

    /// The exchanged rows are the chip's part of the rows with every chip's columns in chip
    /// order.
    #[tokio::test(flavor = "current_thread")]
    async fn exchanges_the_parts() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(exchange_small.topology());
        let rows = Small::SIZE;
        let (local, attended) = (Attended::SIZE / 4, Attended::SIZE);
        let columns: Vec<bf16> = (0..4)
            .flat_map(|chip| {
                (0..4 * rows).flat_map(move |row| {
                    (0..local).map(move |column| value(row, chip * local + column))
                })
            })
            .collect();
        let input = HostTensor::<
            bf16,
            m![
                { Symbol<Shard<4>> },
                { Symbol<Pieces<Small, 4>> },
                Local
            ],
        >::from_vec(columns)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let exchanged = launch(exchange_small, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, Small, Attended]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (chip, part) in exchanged.chunks_exact(rows * attended).enumerate() {
            for (at, got) in part.iter().enumerate() {
                let (row, column) = (chip * rows + at / attended, at % attended);
                assert_eq!(*got, value(row, column), "chip {chip} element {at}");
            }
        }
    }

    #[device(chip = 4)]
    fn root_windows<C: AxisName, W: AxisName, A: AxisName, B: AxisName, E: AxisName>(
        device: &mut Device,
        input: &SourceRoots<A, B, E, W>,
        output: &mut DestinationRoots<A, B, E, W>,
        rows: &Value<Chips>,
        _capacity: &std::marker::PhantomData<C>,
    ) {
        let rows = rows.extent::<m![C]>();
        let exchange = Exchange::<Parallel<4>>::default();
        if rows == A::SIZE {
            exchange.write(device, input.0.view(), output.0.view_mut());
        } else if rows == B::SIZE {
            exchange.write(device, input.1.view(), output.1.view_mut());
        } else {
            exchange.write(device, input.2.view(), output.2.view_mut());
        }
    }

    fn coefficient(index: usize) -> bf16 {
        bf16::from_bits(0x3f00 | ((index * 131 + index / 17) % 1024) as u16)
    }

    pub(super) async fn buffers<C: AxisName, W: AxisName>(
        device: &mut Device,
        work: usize,
    ) -> (Input<C, W>, Output<C, W>) {
        let local_width = W::SIZE / 4;
        let input_per_chip = 4 * C::SIZE * local_width;
        let output_per_chip = C::SIZE * W::SIZE;
        let poison = bf16::from_bits(0x7fc1);
        let input: Input<C, W> = HostTensor::<
            bf16,
            m![{ Chips }, { Symbol<Pieces<C, 4>> }, { Symbol<Part<W, 4>> }],
        >::from_vec((0..4 * input_per_chip).map(|index| {
            if index % input_per_chip < 4 * work * local_width {
                coefficient(index)
            } else {
                poison
            }
        }))
        .to_hbm::<Chips, m![{ Symbol<Pieces<C, 4>> }, { Symbol<Part<W, 4>> }]>(&mut device.pdma)
        .await
        .unwrap();
        let mut output: Output<C, W> = HbmBuffer::alloc_shared(device, output_per_chip * 2)
            .unwrap()
            .try_into()
            .unwrap();
        HostTensor::<bf16, m![{ Chips }, C, W]>::from_vec(std::iter::repeat_n(
            poison,
            4 * output_per_chip,
        ))
        .to_hbm(&mut device.pdma)
        .output(&mut output)
        .await
        .unwrap();
        (input, output)
    }

    pub(super) async fn assert_output<C: AxisName, W: AxisName>(
        device: &mut Device,
        output: &Output<C, W>,
        work: usize,
    ) {
        let local_width = W::SIZE / 4;
        let input_per_chip = 4 * C::SIZE * local_width;
        let output_per_chip = C::SIZE * W::SIZE;
        let poison = bf16::from_bits(0x7fc1);
        let result = output
            .to_host::<m![{ Chips }, C, W]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, actual) in result.into_iter().enumerate() {
            let chip = index / output_per_chip;
            let row = index / W::SIZE % C::SIZE;
            let column = index % W::SIZE;
            let expected = if row < work {
                let source_chip = column / local_width;
                let source_row = chip * work + row;
                coefficient(
                    source_chip * input_per_chip + source_row * local_width + column % local_width,
                )
            } else {
                poison
            };
            assert_eq!(
                actual.to_bits(),
                expected.to_bits(),
                "work {work}, chip {chip}, row {row}, column {column}"
            );
        }
    }

    async fn check_root_windows<C: AxisName, W: AxisName, A: AxisName, B: AxisName, E: AxisName>() {
        let mut device = crate::tests::open(Topology { chips: 4, pes: 8 });
        let geometry = std::marker::PhantomData::<C>;
        let local_width = W::SIZE / 4;
        for work in [A::SIZE, E::SIZE, B::SIZE, A::SIZE] {
            let (input, output) = buffers::<C, W>(&mut device, work).await;
            let rows: Value<Chips> = HostTensor::<i32, m![1]>::from_vec([work as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let input = input.into_buffer();
            let output = output.into_buffer();
            // SAFETY: root_windows reaches the destination through exactly one geometry in
            // each launch. No full-capacity destination argument or concurrent writer is bound.
            unsafe { output.partition() };
            // Prepare alternative root windows on the host. Aliases share their backing allocation;
            // only the selected geometry writes during a launch. Retain every owner through completion.
            let inputs: SourceRoots<A, B, E, W> = (
                input
                    .alias(..4 * A::SIZE * local_width * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
                input
                    .alias(..4 * B::SIZE * local_width * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
                input
                    .alias(..4 * E::SIZE * local_width * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            );
            let mut outputs: DestinationRoots<A, B, E, W> = (
                output
                    .alias(..A::SIZE * W::SIZE * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
                output
                    .alias(..B::SIZE * W::SIZE * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
                output
                    .alias(..E::SIZE * W::SIZE * 2)
                    .unwrap()
                    .try_into()
                    .unwrap(),
            );

            // Reuse the same destination across completed writes, then check rows and tail.
            for _ in 0..2 {
                launch(
                    root_windows,
                    (&mut device, &inputs, &mut outputs, &rows, &geometry),
                )
                .await
                .unwrap();
            }
            let output: Output<C, W> = output.try_into().unwrap();
            assert_output(&mut device, &output, work).await;
        }
    }

    /// Root windows must describe compact parts rather than retain capacity-strided coordinates.
    #[tokio::test(flavor = "current_thread")]
    async fn compact_whole_exchange_preserves_prefix_and_capacity_tail() {
        let _lease = crate::tests::DEVICE.lock().await;
        check_root_windows::<
            axis::Rows<1280>,
            Narrow,
            axis::Rows<256>,
            axis::Rows<768>,
            axis::Rows<1280>,
        >()
        .await;
        check_root_windows::<
            axis::Rows<10496>,
            Width,
            axis::Rows<9472>,
            axis::Rows<9728>,
            axis::Rows<9984>,
        >()
        .await;
    }

    /// `CollectiveMap` satisfies five-level HBM legality and switches TDMA to PDMA at 2 MiB.
    #[test]
    fn collective_mapping_transfer_and_context() {
        use crate::schedule::algebra::{is_hbm, is_legal_mapping, sram_pages};

        assert_eq!(PCIE_THRESHOLD, 2 * 1024 * 1024);
        type Map = super::CollectiveMap<ChipMap<4>, Narrow, Width>;
        assert!(is_legal_mapping::<Map>());
        assert!(is_hbm::<Map>());
        assert_eq!(sram_pages::<bf16, Map>(), 0);

        assert_eq!(super::transfer(0), Transfer::Tdma);
        assert_eq!(super::transfer(PCIE_THRESHOLD - 1), Transfer::Tdma);
        assert_eq!(super::transfer(PCIE_THRESHOLD), Transfer::Pdma);
        assert_eq!(super::transfer(PCIE_THRESHOLD * 2), Transfer::Pdma);

        assert_eq!(super::context(PCIE_THRESHOLD - 1), Context::Tdma);
        assert_eq!(super::context(PCIE_THRESHOLD), Context::Pdma);
    }
}
