//! Every chip's part on every chip, the parts in chip order: chip-local vectors joined into one
//! vector, or the rows of each chip stacked into the rows of all chips.

use super::{ChipMap, Rows, Shard, resolve_transfer};
use crate::schedule::algebra::{Context, Method, Quant, Transfer};
use crate::{
    Module, Op,
    ops::linear::{KChunk, KeptDm, Linear, QuantizedRows},
    tensor::{
        form::{fp8, grouped::Packets},
        live::{BlockPrefix, Live, Partitioned, Small},
        memory::Dm,
        parallel::{Parallel, Part},
    },
};
use core::borrow::Borrow;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Every chip's part on every chip of placement `P`, the parts in chip order.
#[derive(DeviceSend)]
pub struct AllGather<P, Strategy = Whole>(PhantomData<(P, Strategy)>);

impl<P, Strategy> Default for AllGather<P, Strategy> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// The rows of `N` chips' parts of `S` rows each, the parts in chip order.
#[derive(Clone, Debug)]
pub struct Pieces<S, const N: usize>(PhantomData<S>);

impl<S: AxisName, const N: usize> AxisName for Pieces<S, N> {
    const NAME: Ident = Ident::new("Pieces");
    const SIZE: usize = N * S::SIZE;
}

/// All gathered rows arrive in one allocation.
pub struct Whole;

/// The first HEAD rows of every part, then K-1 tiles of T rows per part.
pub struct InTiles<const T: usize, const K: usize, const HEAD: usize>;

/// Rows of one part in a tile.
#[derive(Clone, Debug)]
pub struct TileRows<const T: usize>;

impl<const T: usize> AxisName for TileRows<T> {
    const NAME: Ident = Ident::new("TileRows");
    const SIZE: usize = T;
}

/// One independently allocated gather tile, with every chip's rows in chip order.
pub type Tile<D, const N: usize, W, const T: usize> = Rows<D, N, Pieces<TileRows<T>, N>, W>;

/// Allocates each tensor where the device creates its array.
pub(crate) struct Fresh<X>(pub(crate) X);

impl<D: Scalar, C: M, E: M> Default for Fresh<HbmTensor<D, C, E>> {
    fn default() -> Self {
        Self(HbmTensor::new())
    }
}

/// Independently arriving tiles of R rows from P parts. The first tile uses only
/// HEAD rows at the start of each part's T-row slot.
pub struct Tiled<X, R, const P: usize, const T: usize, const K: usize, const HEAD: usize>(
    pub(crate) [Fresh<X>; K],
    PhantomData<R>,
);

impl<P, I> !Op<I> for AllGather<P, Whole> {}

impl<D: Scalar, W: AxisName, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<HbmTensor<D, m![1], m![W]>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllGather<Parallel<1>>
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
    crate::Module<HbmTensor<D, m![1], m![W]>, PlainEnvArg, &mut ()> for AllGather<Parallel<1>>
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

/// One chip's rows of a launch already hold every column.
impl<X, R, const CONTEXT: Context, const TRANSFER: Transfer, const QUANT: Quant>
    Module<Live<X, R>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()> for AllGather<Parallel<1>>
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
    crate::Module<Live<X, R>, PlainEnvArg, &mut ()> for AllGather<Parallel<1>>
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

/// Each chip's part of the vector `V`, joined into `V` on every chip.
impl<
    D: MaterializableScalar,
    V: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
>
    Module<
        HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>,
        Method<CONTEXT, TRANSFER, QUANT>,
        &mut (),
    > for AllGather<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![V]>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>,
    ) -> Self::Output {
        let use_pdma = const {
            assert!(V::SIZE == Part::<V, N>::SIZE * N);
            assert!(Part::<V, N>::SIZE > 0 && Part::<V, N>::SIZE % 1024 == 0);
            matches!(
                resolve_transfer(CONTEXT, TRANSFER, V::SIZE * D::BITS / 8),
                Transfer::Pdma
            )
        };
        if use_pdma {
            let mut output: HbmTensor<
                D,
                Broadcast<N>,
                m![{ Symbol<Shard<N>> }, { Symbol<Part<V, N>> }],
            > = HbmTensor::new();
            input
                .view()
                .to_hbm_view(&mut device.pdma, output.view_mut());
            // SAFETY: contiguous [Shard, W] has index shard * W::SIZE + local, exactly V order.
            return unsafe { output.reshape::<ChipMap<N>, m![V]>() };
        }
        let input: DmTensor<
            D,
            ChipMap<N>,
            m![1 # 2],
            m![{ Symbol<Part<V, N>> } % 1024 / 4],
            m![{ Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4],
        > = input.to_dm(&mut device.tdma);
        let output = input
            .to_dm::<Broadcast<N>, m![1 # 2], m![{ Symbol<Part<V, N>> } % 1024 / 4], m![
                { Symbol<Shard<N>> }, { Symbol<Part<V, N>> } / 1024, { Symbol<Part<V, N>> } % 4
            ]>(&mut device.tdma)
            .to_hbm::<m![{ Symbol<Shard<N>> }, { Symbol<Part<V, N>> }]>(&mut device.tdma);
        // SAFETY: contiguous [Shard, W] has index shard * W::SIZE + local, exactly V order.
        // Both chip mappings have N slots; consuming the owner preserves exclusive ownership.
        unsafe { output.reshape::<ChipMap<N>, m![V]>() }
    }
}

impl<
    D: MaterializableScalar,
    V: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>, PlainEnvArg, &mut ()>
    for AllGather<Parallel<N>>
{
    type Output = HbmTensor<D, ChipMap<N>, m![V]>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: HbmTensor<D, ChipMap<N>, m![{ Symbol<Part<V, N>> }]>,
    ) -> HbmTensor<D, ChipMap<N>, m![V]> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

/// Each chip's `S` rows, stacked into the rows of all chips on every chip.
impl<
    'x,
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x Rows<D, N, S, W>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllGather<Parallel<N>>
{
    type Output = Rows<D, N, Pieces<S, N>, W>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x Rows<D, N, S, W>,
    ) -> Self::Output {
        let use_pdma = const {
            matches!(
                resolve_transfer(
                    CONTEXT,
                    TRANSFER,
                    Pieces::<S, N>::SIZE * W::SIZE * D::BITS / 8
                ),
                Transfer::Pdma
            )
        };
        let mut output: HbmTensor<D, Broadcast<N>, m![{ Symbol<Shard<N>> }, S, W]> =
            HbmTensor::new();
        if use_pdma {
            input
                .view()
                .to_hbm_view(&mut device.pdma, output.view_mut());
        } else {
            input
                .view()
                .to_hbm_view(&mut device.tdma, output.view_mut());
        }
        // SAFETY: every chip holds the parts in chip order, each its rows in order.
        unsafe { output.reshape() }
    }
}

impl<
    'x,
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const N: usize,
> crate::Module<&'x Rows<D, N, S, W>, PlainEnvArg, &mut ()> for AllGather<Parallel<N>>
{
    type Output = Rows<D, N, Pieces<S, N>, W>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x Rows<D, N, S, W>,
    ) -> Rows<D, N, Pieces<S, N>, W> {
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
    'x,
    S: AxisName,
    W: AxisName,
    const P: usize,
    const N: usize,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&'x QuantizedRows<S, W, P, ChipMap<N>>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for AllGather<Parallel<N>>
{
    type Output = QuantizedRows<Pieces<S, N>, W, P, ChipMap<N>>;

    fn forward(
        &self,
        device: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        input: &'x QuantizedRows<S, W, P, ChipMap<N>>,
    ) -> Self::Output {
        let use_pdma = const {
            assert!(S::SIZE.is_multiple_of(128));
            assert!(W::SIZE.is_multiple_of(P));
            matches!(
                resolve_transfer(CONTEXT, TRANSFER, Pieces::<S, N>::SIZE * W::SIZE),
                Transfer::Pdma
            )
        };
        let mut codes: HbmTensor<
            f8e4m3,
            Broadcast<N>,
            m![
                { Symbol<Shard<N>> },
                S / 128,
                W / ({ Symbol<KChunk<W, P>> }),
                S % 128,
                W % ({ Symbol<KChunk<W, P>> })
            ],
        > = HbmTensor::new();
        let mut scales: HbmTensor<f32, Broadcast<N>, m![{ Symbol<Shard<N>> }, S]> =
            HbmTensor::new();
        if use_pdma {
            input
                .codes
                .view()
                .to_hbm_view(&mut device.pdma, codes.view_mut());
            input
                .scales
                .view()
                .to_hbm_view(&mut device.pdma, scales.view_mut());
        } else {
            input
                .codes
                .view()
                .to_hbm_view(&mut device.tdma, codes.view_mut());
            input
                .scales
                .view()
                .to_hbm_view(&mut device.tdma, scales.view_mut());
        }
        // SAFETY: `Shard<N>` outermost over `[S / 128, P, 128, W / P]` matches `[Pieces<S, N> / 128, P, 128, W / P]`.
        unsafe {
            QuantizedRows {
                codes: codes.reshape(),
                scales: scales.reshape(),
            }
        }
    }
}

impl<
    'x,
    S: AxisName,
    W: AxisName,
    PlainEnvArg: crate::schedule::algebra::PlainEnv,
    const P: usize,
    const N: usize,
> crate::Module<&'x QuantizedRows<S, W, P, ChipMap<N>>, PlainEnvArg, &mut ()>
    for AllGather<Parallel<N>>
{
    type Output = QuantizedRows<Pieces<S, N>, W, P, ChipMap<N>>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut furiosa_opt_std::prelude::Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &'x QuantizedRows<S, W, P, ChipMap<N>>,
    ) -> QuantizedRows<Pieces<S, N>, W, P, ChipMap<N>> {
        crate::Module::forward(
            self,
            device,
            <Method<{ Context::Main }>>::default(),
            state,
            input,
        )
    }
}

impl<'x, D, S, W, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Op<&'x Rows<D, N, S, W>> for AllGather<Parallel<N>, InTiles<T, K, HEAD>>
where
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    type Output = Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>;

    fn forward(&self, device: &mut Device, input: &'x Rows<D, N, S, W>) -> Self::Output {
        self.tiles(device, input, Live::all())
    }
}

/// Gather only tiles intersecting each chip's live interval, retaining the capacity stride
/// between the gathered parts. A partial tile may also transfer padding; only the returned
/// intervals are live. Empty intervals transfer no rows.
impl<'x, D, S, W, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Op<&'x Live<&Rows<D, N, S, W>, S>> for AllGather<Parallel<N>, InTiles<T, K, HEAD>>
where
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    type Output = Partitioned<Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>, S, N>;

    fn forward(&self, device: &mut Device, input: &'x Live<&Rows<D, N, S, W>, S>) -> Self::Output {
        let interval = input.with(());
        Partitioned::new(self.tiles(device, input.value(), interval), interval)
    }
}

/// Preserve the checked block-prefix contract while gathering its independently arriving tiles.
impl<'x, D, S, W, B, const N: usize, const T: usize, const K: usize, const HEAD: usize>
    Op<&'x BlockPrefix<&Rows<D, N, S, W>, S, B>> for AllGather<Parallel<N>, InTiles<T, K, HEAD>>
where
    D: MaterializableScalar,
    S: AxisName,
    W: AxisName,
    B: AxisName,
    [Fresh<Tile<D, N, W, T>>; K]: Default,
{
    type Output = BlockPrefix<Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>, S, B>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x BlockPrefix<&Rows<D, N, S, W>, S, B>,
    ) -> Self::Output {
        input.with(self.tiles(device, input.value(), input.interval()))
    }
}

impl<const N: usize, const T: usize, const K: usize, const HEAD: usize>
    AllGather<Parallel<N>, InTiles<T, K, HEAD>>
{
    fn tiles<D: MaterializableScalar, S: AxisName, W: AxisName>(
        &self,
        device: &mut Device,
        input: &Rows<D, N, S, W>,
        interval: Live<(), S>,
    ) -> Tiled<Tile<D, N, W, T>, Pieces<S, N>, N, T, K, HEAD>
    where
        [Fresh<Tile<D, N, W, T>>; K]: Default,
    {
        const { assert!(K > 0 && HEAD > 0 && HEAD <= T && HEAD + (K - 1) * T == S::SIZE) };
        type L<const T: usize> = Symbol<TileRows<T>>;
        type Slots<const N: usize, W, const T: usize> = m![{ Symbol<Shard<N>> }, { L<T> }, W];
        let mut tiles: [Fresh<Tile<D, N, W, T>>; K] = Default::default();
        if interval.rows() > 0 && interval.start() < HEAD {
            // SAFETY: the part's first rows in order into the start of each slot; only the row axis
            // is renamed.
            let source = unsafe {
                input
                    .view()
                    .tile::<m![S], HEAD, m![S = ({ L<HEAD> }) # S, W]>(0)
                    .reshape::<ChipMap<N>, m![{ L<HEAD> } # S, W]>()
            };
            // SAFETY: every chip holds the first rows of the parts in chip order, each in order.
            let target = unsafe {
                tiles[0]
                .0
                .view_mut()
                .reshape::<Broadcast<N>, Slots<N, W, T>>()
                .tile::<m![{ L<T> }], HEAD, m![
                    { Symbol<Shard<N>> },
                    { L<T> } = ({ L<HEAD> }) #{!} ({ L<T> }),
                    W
                ]>(0)
                .reshape::<Broadcast<N>, m![{ Symbol<Shard<N>> }, { L<HEAD> } #{!} ({ L<T> }), W]>()
            };
            source.to_hbm_view(&mut device.tdma, target);
        }
        #[unroll]
        for t in 0..K - 1 {
            let begin = HEAD + T * t;
            if interval.rows() > 0
                && interval.start() < begin + T
                && interval.start() + interval.rows() > begin
            {
                // SAFETY: as for the first tile, the part's rows from `HEAD + T * t` in order.
                let source = unsafe {
                    input
                        .view()
                        .tile::<m![S], T, m![S = ({ L<T> }) # S, W]>(HEAD + T * t)
                        .reshape::<ChipMap<N>, m![{ L<T> } # S, W]>()
                };
                // SAFETY: every chip holds the tile's rows of the parts in chip order, each in order.
                let target = unsafe {
                    tiles[t + 1]
                        .0
                        .view_mut()
                        .reshape::<Broadcast<N>, Slots<N, W, T>>()
                };
                source.to_hbm_view(&mut device.tdma, target);
            }
        }
        Tiled(tiles, PhantomData)
    }
}

#[derive(DeviceSend)]
pub struct GatherLinear<L, P> {
    pub linear: L,
    _placement: PhantomData<P>,
}

impl<L, P> GatherLinear<L, P> {
    pub fn new(linear: L) -> Self {
        Self {
            linear,
            _placement: PhantomData,
        }
    }
}

impl<'x, In: AxisName, Out: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<S, In, P, ChipMap<2>>>
    for GatherLinear<
        Linear<In, Out, ChipMap<2>, fp8::Rows<m![In], m![Out], W, Sc, Format>>,
        Parallel<2>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Out>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Out]>>,
{
    type Output = HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Pieces<S, 2>> }, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<S, In, P, ChipMap<2>>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        self.linear.forward_gathered(device, input, &mut output);
        output
    }
}

/// Output of a gathered DM-resident projection, keeping paired-cluster layout for 256-row blocks.
pub struct GatheredKeptDm<In: AxisName, Out: AxisName, S: AxisName, Chips: M = ChipMap<2>>(
    pub(crate) KeptDm<bf16, In, Out, Pieces<S, 2>, Chips>,
);

impl<'x, In: AxisName, Out: AxisName, S: AxisName, const P: usize, W, Sc, Format>
    Op<&'x QuantizedRows<S, In, P, ChipMap<2>>>
    for GatherLinear<
        Dm<Linear<In, Out, ChipMap<2>, fp8::Rows<m![In], m![Out], W, Sc, Format>>>,
        Parallel<2>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Out>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Out]>>,
{
    type Output = GatheredKeptDm<In, Out, S, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x QuantizedRows<S, In, P, ChipMap<2>>,
    ) -> Self::Output {
        GatheredKeptDm(self.linear.0.forward_gathered_kept_dm(device, input))
    }
}

impl<'x, In: AxisName, Out: AxisName, P: AxisName, W, Sc>
    Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for GatherLinear<
        Linear<
            In,
            Out,
            ChipMap<2>,
            fp8::Rows<
                m![In],
                m![Out],
                W,
                Sc,
                crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
            >,
        >,
        Parallel<2>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Out>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Out]>>,
{
    type Output = Small<HbmTensor<bf16, ChipMap<2>, m![P, Out]>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        Op::forward(&self.linear, device, input)
    }
}

impl<'x, In: AxisName, Out: AxisName, P: AxisName, W, Sc>
    Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for GatherLinear<
        Dm<
            Linear<
                In,
                Out,
                ChipMap<2>,
                fp8::Rows<
                    m![In],
                    m![Out],
                    W,
                    Sc,
                    crate::ops::linear::PackedTile<crate::tensor::form::grouped::DefaultTile>,
                >,
            >,
        >,
        Parallel<2>,
    >
where
    W: Borrow<HbmTensor<f8e4m3, ChipMap<2>, Packets<In, Out>>>,
    Sc: Borrow<HbmTensor<f32, ChipMap<2>, m![Out]>>,
{
    type Output = crate::ops::linear::rows::grouped::SmallDpKept<In, Out, P, ChipMap<2>>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        self.linear.0.forward_small_kept_dm(device, &input.0)
    }
}

#[derive(DeviceSend)]
pub struct GatherLinearPair<L0, L1, P> {
    pub first: L0,
    pub second: L1,
    _placement: PhantomData<P>,
}

impl<L0, L1, P> GatherLinearPair<L0, L1, P> {
    pub fn new(first: L0, second: L1) -> Self {
        Self {
            first,
            second,
            _placement: PhantomData,
        }
    }
}

impl<'x, In: AxisName, O0: AxisName, O1: AxisName, S: AxisName, W0, W1> Op<&'x Rows<bf16, 2, S, In>>
    for GatherLinearPair<
        Linear<In, O0, ChipMap<2>, W0>,
        Linear<In, O1, ChipMap<2>, W1>,
        Parallel<2>,
    >
where
    W0: Borrow<HbmTensor<bf16, ChipMap<2>, m![O0, In]>>,
    W1: Borrow<HbmTensor<bf16, ChipMap<2>, m![O1, In]>>,
{
    type Output = (
        Rows<bf16, 2, Pieces<S, 2>, In>,
        Rows<bf16, 2, Pieces<S, 2>, O0>,
        Rows<bf16, 2, Pieces<S, 2>, O1>,
    );

    fn forward(&self, device: &mut Device, input: &'x Rows<bf16, 2, S, In>) -> Self::Output {
        crate::ops::linear::rows::forward_gathered_bf16_pair::<In, O0, O1, S>(
            device,
            input,
            self.first.tensor(),
            self.second.tensor(),
        )
    }
}

impl<'x, In: AxisName, O0: AxisName, O1: AxisName, P: AxisName, W0, W1>
    Op<&'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>>
    for GatherLinearPair<
        Linear<In, O0, ChipMap<2>, W0>,
        Linear<In, O1, ChipMap<2>, W1>,
        Parallel<2>,
    >
where
    W0: Borrow<HbmTensor<bf16, ChipMap<2>, m![O0, In]>>,
    W1: Borrow<HbmTensor<bf16, ChipMap<2>, m![O1, In]>>,
{
    type Output = (
        Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
        Small<HbmTensor<bf16, ChipMap<2>, m![P, O0]>>,
        Small<HbmTensor<bf16, ChipMap<2>, m![P, O1]>>,
    );

    fn forward(
        &self,
        device: &mut Device,
        input: &'x Small<HbmTensor<bf16, ChipMap<2>, m![P, In]>>,
    ) -> Self::Output {
        type Pad128 = crate::tensor::axis::Rows<128>;
        const {
            assert!(Pad128::SIZE.is_multiple_of(P::SIZE));
        }
        let mut copy: HbmTensor<bf16, ChipMap<2>, m![P, In]> = HbmTensor::new();
        input
            .0
            .view()
            .to_hbm_view(&mut device.tdma, copy.view_mut());
        if const {
            P::SIZE == 64
                && In::SIZE.is_multiple_of(16 * 8)
                && P::SIZE * (In::SIZE / 16) * 2 <= crate::specialize::TRF
                && O0::SIZE.is_multiple_of(In::SIZE / 16)
                && O1::SIZE.is_multiple_of(In::SIZE / 16)
                && O0::SIZE <= 4 * (In::SIZE / 16)
                && O1::SIZE <= 4 * (In::SIZE / 16)
                && O0::SIZE.is_multiple_of(16 * 16)
                && O1::SIZE.is_multiple_of(16 * 16)
        } {
            let (o0, o1) =
                crate::ops::linear::rows::forward_small_bf16_pair::<In, O0, O1, P, ChipMap<2>>(
                    device,
                    &input.0,
                    self.first.affine.weight.borrow(),
                    self.second.affine.weight.borrow(),
                );
            return (Small(copy), Small(o0), Small(o1));
        }
        let mut padded: HbmTensor<bf16, ChipMap<2>, m![Pad128, In]> = HbmTensor::new();
        for blk in 0..Pad128::SIZE / P::SIZE {
            // SAFETY: `Pad128` is a multiple of `P`; repeating `P` rows keeps all rows finite.
            let dst = unsafe {
                padded
                    .view_mut()
                    .reshape::<ChipMap<2>, m![Pad128 / P, P, In]>()
            }
            .tile::<m![Pad128 / P], 1, m![Pad128 / P = 1 #{!} (Pad128 / P), P, In]>(blk);
            input.0.view().to_hbm_view(&mut device.tdma, dst);
        }
        let out0_full = Op::forward(&self.first, device, &padded);
        let out1_full = Op::forward(&self.second, device, &padded);
        let mut o0: HbmTensor<bf16, ChipMap<2>, m![P, O0]> = HbmTensor::new();
        let mut o1: HbmTensor<bf16, ChipMap<2>, m![P, O1]> = HbmTensor::new();
        // SAFETY: `Pad128` is a multiple of `P`; tile 0 holds the first `P` rows.
        unsafe {
            out0_full
                .view()
                .reshape::<ChipMap<2>, m![Pad128 / P, P, O0]>()
        }
        .tile::<m![Pad128 / P], 1, m![Pad128 / P = 1 # (Pad128 / P), P, O0]>(0)
        .to_hbm_view(&mut device.tdma, o0.view_mut());
        // SAFETY: `Pad128` is a multiple of `P`; tile 0 holds the first `P` rows.
        unsafe {
            out1_full
                .view()
                .reshape::<ChipMap<2>, m![Pad128 / P, P, O1]>()
        }
        .tile::<m![Pad128 / P], 1, m![Pad128 / P = 1 # (Pad128 / P), P, O1]>(0)
        .to_hbm_view(&mut device.tdma, o1.view_mut());
        (Small(copy), Small(o0), Small(o1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::collective::tests::{Small, value};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Vocabulary = 131072, Width = 5376];

    #[device(chip = 2)]
    fn gather(
        device: &mut Device,
        input: HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Part<Vocabulary, 2>> }]>,
    ) -> HbmTensor<bf16, ChipMap<2>, m![Vocabulary]> {
        Module::forward(
            &AllGather::<Parallel<2>>::default(),
            device,
            (),
            &mut (),
            input,
        )
    }

    #[tokio::test(flavor = "current_thread")]
    async fn preserves_vocabulary_order() {
        type Local = Part<Vocabulary, 2>;
        let mut device = crate::tests::open(gather.topology());
        let values: Vec<_> = (0..Vocabulary::SIZE)
            .map(|i| {
                bf16::from_f32(
                    f32::from(u16::try_from(i % 251).unwrap())
                        + 512.0 * f32::from(u16::try_from(i / Local::SIZE).unwrap()),
                )
            })
            .collect();
        let input: HbmTensor<bf16, ChipMap<2>, m![Local]> =
            HostTensor::<bf16, m![{ Symbol<Shard<2>> }, Local]>::from_vec(values.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let output = launch(gather, (&mut device, input)).await.unwrap();
        let output = output
            .to_host::<m![{ Symbol<Shard<2>> }, Vocabulary]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for chip in output.chunks_exact(Vocabulary::SIZE) {
            assert_eq!(chip, values);
        }
    }

    #[device(chip = 4)]
    fn gather_small(
        device: &mut Device,
        input: &Rows<bf16, 4, Small, Width>,
    ) -> Rows<bf16, 4, Pieces<Small, 4>, Width> {
        Module::forward(
            &AllGather::<Parallel<4>>::default(),
            device,
            (),
            &mut (),
            input,
        )
    }

    /// `AllGather` dispatches `Transfer::Tdma` vs `Transfer::Pdma` and plain `()` from `Method`.
    #[test]
    fn all_gather_honors_method_transfer() {
        let _check: fn(
            &mut Device,
            &Rows<bf16, 4, Small, Width>,
            HbmTensor<bf16, ChipMap<2>, m![{ Symbol<Part<Vocabulary, 2>> }]>,
        ) -> (
            Rows<bf16, 4, Pieces<Small, 4>, Width>,
            HbmTensor<bf16, ChipMap<2>, m![Vocabulary]>,
        ) = |device, rows, vec| {
            let op4 = AllGather::<Parallel<4>>::default();
            let op2 = AllGather::<Parallel<2>>::default();
            let _ = Module::forward(
                &op4,
                device,
                Method::<{ Context::Tdma }, { Transfer::Tdma }>,
                &mut (),
                rows,
            );
            let r = Module::forward(
                &op4,
                device,
                Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                &mut (),
                rows,
            );
            let v = Module::forward(
                &op2,
                device,
                Method::<{ Context::Pdma }, { Transfer::Pdma }>,
                &mut (),
                vec,
            );
            (r, v)
        };
    }

    /// The gathered rows are every chip's part in chip order, on every chip.
    #[tokio::test(flavor = "current_thread")]
    async fn gathers_the_parts() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(gather_small.topology());
        let (rows, width) = (Small::SIZE, Width::SIZE);
        let parts: Vec<bf16> = (0..4 * rows)
            .flat_map(|row| (0..width).map(move |column| value(row, column)))
            .collect();
        let input = HostTensor::<bf16, m![{ Symbol<Shard<4>> }, Small, Width]>::from_vec(parts)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let gathered = launch(gather_small, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, { Symbol<Pieces<Small, 4>> }, Width]>(
                &mut device.pdma,
            )
            .await
            .unwrap()
            .into_vec();
        for (chip, rows) in gathered.chunks_exact(4 * rows * width).enumerate() {
            for (at, got) in rows.iter().enumerate() {
                assert_eq!(
                    *got,
                    value(at / width, at % width),
                    "chip {chip} element {at}"
                );
            }
        }
    }
}
