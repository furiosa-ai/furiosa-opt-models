//! BF16 rows times a transposed BF16 matrix.
//!
//! - A slice holds 128 inputs of each row against a block of the outputs, both whole bursts of memory,
//!   and the inputs' parts add across slices.
//! - Rows come in tiles that the clusters split: one tile multiplies while the next fills its
//!   registers and the one after it arrives.
//! - One row alone lies on both clusters. Its sums are FP32; a BF16 output rounds each once.

use crate::functional::elementwise::cast;
use crate::functional::linear::{Linear, linear};
use crate::functional::shape::Tiles;
use crate::primitives::contract::{LaneMode, Nest};
use crate::primitives::order::{Dense, Lanes as _, Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, contramap, map, reduce, zip_with,
};
use crate::tensor::{dm, hbm, layout::BroadcastClusters as Cluster, prelude::*, view};
use core::borrow::Borrow;
use core::marker::PhantomData;

/// Both clusters hold a copy.
type Both = m![2];

/// The slices a cluster gives each block of outputs: one for every 128 inputs, a power of two.
#[derive(Clone, Debug)]
struct Ring<I>(PhantomData<I>);

impl<I: AxisName> AxisName for Ring<I> {
    const NAME: Ident = Ident::new("Ring");
    const SIZE: usize = {
        assert!(
            I::SIZE > 0 && I::SIZE.is_multiple_of(128) && I::SIZE <= 128 * 256,
            "whole bursts of inputs split over the slices"
        );
        (I::SIZE / 128).next_power_of_two()
    };
}

/// The outputs one slice computes: the fewest whole bursts of BF16 that the rings share.
#[derive(Clone, Debug)]
struct Block<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Block<I, O> {
    const NAME: Ident = Ident::new("Block");
    const SIZE: usize = {
        assert!(
            O::SIZE > 0 && O::SIZE.is_multiple_of(128),
            "blocks of whole bursts split the outputs"
        );
        let mut outputs = 128;
        while !O::SIZE.is_multiple_of(outputs) || O::SIZE / outputs > 256 / Ring::<I>::SIZE {
            outputs += 128;
        }
        outputs
    };
}

/// The matrix rows a slice holds at once: the most, at most 256, whose packets split its block.
#[derive(Clone, Debug)]
struct Height<I, O>(PhantomData<(I, O)>);

impl<I: AxisName, O: AxisName> AxisName for Height<I, O> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = {
        let mut rows = 256;
        while !Block::<I, O>::SIZE.is_multiple_of(rows) {
            rows /= 2;
        }
        rows
    };
}

type B<I, O> = Symbol<Block<I, O>>;
type Rings<I> = m![256 / ({ Symbol<Ring<I>> })];
type Parts<I> = m![I / 128 # ({ Symbol<Ring<I>> })];
type Share<I> = m![I % 128];
type Slices<I, O> = m![O / ({ B<I, O> }) # ({ Rings<I> }), { Parts<I> }];
type Reduced<I, O> = m![O / ({ B<I, O> }) # ({ Rings<I> }), 1 # ({ Symbol<Ring<I>> })];

/// The matrix rows of a tile, and the tiles of a block.
type Tall<I, O> = m![O % ({ Symbol<Height<I, O>> })];
type Stack<I, O> = m![O % ({ B<I, O> }) / ({ Symbol<Height<I, O>> })];
type Placed<I, O> = m![1 #{!} ({ Stack<I, O> }), { Tall<I, O> }];
type Weight<P, K, I, O> = DmTensor<bf16, P, K, Slices<I, O>, m![{ Tall<I, O> }, { Share<I> }]>;

impl<I: AxisName, O: AxisName> Height<I, O> {
    /// Tile `at` of `weight`, on each cluster of `K`.
    #[inline(always)]
    fn land<P: M, K: M>(
        device: &mut Device,
        weight: &HbmTensor<bf16, P, m![O, I]>,
        at: usize,
    ) -> Weight<P, K, I, O> {
        let weight = contramap::<
            DmTensor<bf16, P, Both, Slices<I, O>, m![{ Tall<I, O> }, { Share<I> }]>,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<Stack<I, O>, 1, m![O / ({ B<I, O> }), { Tall<I, O> } # ({ B<I, O> }), I], _>(
                weight.view(),
                at,
            ),
        );
        // Both clusters hold the tile, whichever rows each multiplies.
        view::relabel(weight)
    }
}

// The rows of a tile, eight of a cluster's in each slice that a product leaves in.
axes![RowTile = 128];

/// The tiles of the rows, in row order.
type Ts<R> = Symbol<Tiles<R, RowTile>>;
type Halves = m![RowTile / 64];
type Landed<P, I, O> = DmTensor<bf16, P, Halves, Slices<I, O>, m![RowTile % 64, { Share<I> }]>;
type Register<P, I, O> =
    TrfTensor<bf16, P, Halves, Slices<I, O>, m![RowTile % 8], m![RowTile % 64 / 8, { Share<I> }]>;
type Product<P, I, O> = DmTensor<
    bf16,
    P,
    Halves,
    m![O / ({ B<I, O> }) # ({ Rings<I> }), RowTile % 64 / 8 # ({ Symbol<Ring<I>> })],
    m![RowTile % 8, { Tall<I, O> }],
>;

impl RowTile {
    /// Tile `at` of `input`, a copy in every block's slices.
    #[inline(always)]
    fn land<I: AxisName, O: AxisName, R: AxisName, P: M>(
        device: &mut Device,
        input: &HbmTensor<bf16, P, m![R, I]>,
        at: usize,
    ) -> Landed<P, I, O> {
        let rows = contramap::<
            DmTensor<
                bf16,
                P,
                Halves,
                m![{ Rings<I> }, { Parts<I> }],
                m![RowTile % 64, { Share<I> }],
            >,
            { Transport::Tdma },
            (),
            _,
        >(
            device,
            view::tile::<Ts<R>, 1, m![1 # ({ Ts<R> }), RowTile, I], _>(
                view::relabel::<HbmTensorView<_, P, m![{ Ts<R> }, RowTile, I]>, _>(input.view()),
                at,
            ),
        );
        view::relabel(rows)
    }

    #[inline(always)]
    fn fill<I: AxisName, O: AxisName, P: M>(
        device: &mut Device,
        rows: &Landed<P, I, O>,
    ) -> Register<P, I, O> {
        contramap::<TrfTensor<_, _, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            rows.view(),
        )
    }

    /// A tile of rows by a tile of the matrix, each sum rounded once.
    #[inline(always)]
    fn multiply<I: AxisName, O: AxisName, P: M>(
        device: &mut Device,
        weight: &Weight<P, Halves, I, O>,
        rows: &Register<P, I, O>,
    ) -> Product<P, I, O> {
        contract(
            device,
            Contract::<
                Product<P, I, O>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<m![{ Tall<I, O> }, { Share<I> } / 16], m![I % 16]>,
                    Packets<m![{ Tall<I, O> }, { Share<I> } / 32, RowTile % 64 / 8], m![I % 32]>,
                    Packets<m![{ Tall<I, O> }, RowTile % 64 / 8], m![1]>,
                    Packets<
                        m![{ Tall<I, O> }, RowTile % 64 / 8],
                        m![RowTile % 8],
                        Turned<m![{ Tall<I, O> } / 4, RowTile % 8], m![O % 4]>,
                    >,
                >,
            >::then(LaneMode::Interleaved, |x| {
                x.reduce_slices::<{ ReduceOp::Sum }, _, Tall<I, O>>()
                    .plain()
            }),
            (weight.view(), rows, ()),
        )
    }

    /// Tile `at` of the rows, of the columns of the matrix's tile `tile`, into `output`.
    #[inline(always)]
    fn store<I: AxisName, O: AxisName, R: AxisName, P: M>(
        device: &mut Device,
        product: &Product<P, I, O>,
        output: &mut HbmTensor<bf16, P, m![R, O]>,
        (at, tile): (usize, usize),
    ) {
        type Columns<I, O> = m![O / ({ B<I, O> }), { Placed<I, O> }];
        let output = view::relabel::<HbmTensorViewMut<_, P, m![{ Ts<R> }, RowTile, O]>, _>(
            output.view_mut(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                product.view(),
                view::tile::<Stack<I, O>, 1, m![1 #{!} ({ Ts<R> }), RowTile, { Columns<I, O> }], _>(
                    view::tile::<Ts<R>, 1, m![1 #{!} ({ Ts<R> }), RowTile, O], _>(output, at),
                    tile,
                ),
            ),
        );
    }
}

/// Rows into rows, a tile at a time.
impl<I: AxisName, O: AxisName, R: AxisName, P: M, W> Linear
    for (
        &HbmTensor<bf16, P, m![R, I]>,
        &W,
        &(),
        &mut HbmTensor<bf16, P, m![R, O]>,
    )
where
    W: Borrow<HbmTensor<bf16, P, m![O, I]>>,
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        const {
            assert!(
                Ring::<I>::SIZE >= 8,
                "a product's rows leave in eight slices"
            )
        };
        let (input, weight, (), output) = self;
        let last = const { <Ts<R> as M>::SIZE - 1 };
        for tile in 0..<Stack<I, O> as M>::SIZE {
            let first = RowTile::land(device, input, 0);
            let weight = Height::<I, O>::land(device, weight.borrow(), tile);
            let mut rows = RowTile::land(device, input, last.min(1));
            let mut register = RowTile::fill(device, &first);
            for at in 0..last {
                let product = RowTile::multiply(device, &weight, &register);
                register = RowTile::fill(device, &rows);
                rows = RowTile::land(device, input, (at + 2).min(last));
                RowTile::store(device, &product, output, (at, tile));
            }
            let product = RowTile::multiply(device, &weight, &register);
            RowTile::store(device, &product, output, (last, tile));
        }
    }
}

/// One row's FP32 product with each row of a matrix; `E` is the row where its tensor holds it.
impl<I: AxisName, O: AxisName, E: M, P: M> Linear
    for (
        HbmTensorView<'_, bf16, P, E>,
        &HbmTensor<bf16, P, m![O, I]>,
        &(),
    )
{
    type Output = HbmTensor<f32, P, m![O]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<f32, P, m![O]> {
        let (input, weight, ()) = self;
        let input = contramap::<
            DmTensor<bf16, P, Both, m![{ Rings<I> }, { Parts<I> }], Share<I>>,
            { Transport::Tdma },
            (),
            _,
        >(device, input);
        let input: DmTensor<bf16, P, Both, Slices<I, O>, Share<I>> = view::relabel(input);
        let input = contramap::<
            TrfTensor<bf16, P, Both, Slices<I, O>, m![1], m![1, { Share<I> }]>,
            { Transport::Direct(Tu::Sub) },
            (),
            _,
        >(device, input.view());
        let mut sums: DmTensor<f32, P, Both, Reduced<I, O>, m![O % ({ B<I, O> })]> = dm();
        for at in 0..<Stack<I, O> as M>::SIZE {
            let weight = Height::<I, O>::land::<P, Both>(device, weight, at);
            contract(
                &mut *device,
                Contract::<
                    DmTensor<f32, P, Both, Reduced<I, O>, Placed<I, O>>,
                    { Transport::Direct(Tu::Main) },
                    Nest<
                        Packets<m![{ Tall<I, O> }, { Share<I> } / 16], m![I % 16]>,
                        Packets<m![{ Tall<I, O> }, { Share<I> } / 32], m![I % 32]>,
                        Packets<Tall<I, O>, m![1]>,
                        Packets<Tall<I, O>, m![1 # 8], Turned<m![{ Tall<I, O> } / 2], m![O % 2]>>,
                    >,
                >::then(LaneMode::Interleaved, |x| {
                    x.reduce_slices::<{ ReduceOp::Sum }, _, Tall<I, O>>()
                        .plain()
                }),
                (
                    weight.view(),
                    &input,
                    view::tile::<Stack<I, O>, 1, Placed<I, O>, _>(sums.view_mut(), at),
                ),
            );
        }
        contramap::<HbmTensor<f32, P, m![O]>, { Transport::Tdma }, (), _>(device, &sums)
    }
}

/// One row's product with each row of a matrix, rounded once.
impl<I: AxisName, O: AxisName, P: M> Linear
    for (
        &HbmTensor<bf16, P, m![I]>,
        &HbmTensor<bf16, P, m![O, I]>,
        &(),
    )
{
    type Output = HbmTensor<bf16, P, m![O]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, P, m![O]> {
        let (input, weight, bias) = self;
        let sums = linear(&mut *device, (input.view(), weight, bias));
        type Whole<D, P, O> = DmTensor<D, P, Both, m![1 # 256], m![O]>;
        let sums = contramap::<Whole<f32, P, O>, { Transport::Tdma }, (), _>(device, &sums);
        let rounded: Whole<bf16, P, O> = cast(&mut *device, sums);
        contramap::<HbmTensor<_, _, _>, { Transport::Tdma }, (), _>(device, &rounded)
    }
}

/// A row read as its heads in order.
impl<I: AxisName, O: AxisName, Heads: AxisName, Head: AxisName, P: M> Linear
    for (
        &HbmTensor<bf16, P, m![Heads, Head]>,
        &HbmTensor<bf16, P, m![O, I]>,
        &(),
    )
{
    type Output = HbmTensor<bf16, P, m![O]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> HbmTensor<bf16, P, m![O]> {
        const { assert!(I::SIZE == Heads::SIZE * Head::SIZE) };
        let (input, weight, bias) = self;
        let input = view::alias::<m![I], _, _, _>(input);
        linear(device, (&*input, weight, bias))
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M> Linear
    for (
        &HbmTensor<f32, C, m![R, In]>,
        &HbmTensor<f32, C, m![Out, In]>,
        &(),
    )
{
    type Output = HbmTensor<f32, C, m![R, Out]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256);
            assert!(In::SIZE > 0 && In::SIZE.is_multiple_of(512));
            assert!(Out::SIZE > 0 && Out::SIZE.is_multiple_of(8));
        };
        type XTile<R, In, C> = DmTensor<f32, C, Cluster, m![R # 256], m![In % 512]>;
        type WTile<Out, In, C> = DmTensor<f32, C, Cluster, m![256], m![Out % 8, In % 512]>;
        type ProdTile<R, Out, In, C> =
            DmTensor<f32, C, Cluster, m![R # 256], m![Out % 8, In % 512]>;
        type Out8<R, Out, C> = DmTensor<f32, C, Cluster, m![R # 256], m![Out % 8]>;
        type XOrder<In> = Packets<m![In % 512 / 8], m![In % 8]>;
        type ProdOrder<Out, In> = Packets<m![Out % 8, In % 512 / 8], m![In % 8]>;

        let (input, weight, ()) = self;
        let x_chunks =
            view::relabel::<HbmTensorView<'_, f32, C, m![R, In / 512, In % 512]>, _>(input.view());
        let w_blocks = view::relabel::<
            HbmTensorView<'_, f32, C, m![Out / 8, Out % 8, In / 512, In % 512]>,
            _,
        >(weight.view());
        let mut out: HbmTensor<f32, C, m![R, Out / 8, Out % 8]> = hbm();

        for blk in 0..Out::SIZE / 8 {
            let w_blk = view::tile::<
                m![Out / 8],
                1,
                m![Out / 8 = 1 # (Out / 8), Out % 8, In / 512, In % 512],
                _,
            >(w_blocks.clone(), blk);
            let x0 = contramap::<XTile<R, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![In / 512], 1, m![R, In / 512 = 1 # (In / 512), In % 512], _>(
                    x_chunks.clone(),
                    0,
                ),
            );
            let x0_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![R # 256], m![In % 512]>,
                { Transport::Direct(Tu::Sub) },
                XOrder<In>,
                _,
            >(&mut *device, x0.view());
            let w0 = contramap::<WTile<Out, In, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![In / 512],
                    1,
                    m![
                        Out / 8 = 1 # (Out / 8),
                        Out % 8,
                        In / 512 = 1 # (In / 512),
                        In % 512
                    ],
                    _,
                >(w_blk.clone(), 0),
            );
            let w0_view = view::relabel::<
                DmTensorView<'_, f32, C, Cluster, m![R # 256], m![Out % 8, In % 512]>,
                _,
            >(w0.view());
            let p0: ProdTile<R, Out, In, C> = map(
                &mut *device,
                Map::<ProdTile<R, Out, In, C>, ProdOrder<Out, In>>::on(|w| {
                    w.fp(|w| w.mul(&x0_vrf))
                }),
                w0_view,
            );
            let mut acc: Out8<R, Out, C> = reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Sum },
                    Out8<R, Out, C>,
                    Along<In, ProdOrder<Out, In>, m![Out % 8], Dense>,
                >::on(|v| v.fours(), |s| s.pad()),
                p0.view(),
            );
            for chunk in 1..In::SIZE / 512 {
                let x_c = contramap::<XTile<R, In, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<m![In / 512], 1, m![R, In / 512 = 1 # (In / 512), In % 512], _>(
                        x_chunks.clone(),
                        chunk,
                    ),
                );
                let x_vrf = contramap::<
                    VrfTensor<f32, C, Cluster, m![R # 256], m![In % 512]>,
                    { Transport::Direct(Tu::Sub) },
                    XOrder<In>,
                    _,
                >(&mut *device, x_c.view());
                let w_c = contramap::<WTile<Out, In, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<
                        m![In / 512],
                        1,
                        m![
                            Out / 8 = 1 # (Out / 8),
                            Out % 8,
                            In / 512 = 1 # (In / 512),
                            In % 512
                        ],
                        _,
                    >(w_blk.clone(), chunk),
                );
                let w_view = view::relabel::<
                    DmTensorView<'_, f32, C, Cluster, m![R # 256], m![Out % 8, In % 512]>,
                    _,
                >(w_c.view());
                let prod: ProdTile<R, Out, In, C> = map(
                    &mut *device,
                    Map::<ProdTile<R, Out, In, C>, ProdOrder<Out, In>>::on(|w| {
                        w.fp(|w| w.mul(&x_vrf))
                    }),
                    w_view,
                );
                let partial: Out8<R, Out, C> = reduce(
                    &mut *device,
                    Reduce::<
                        { ReduceOp::Sum },
                        Out8<R, Out, C>,
                        Along<In, ProdOrder<Out, In>, m![Out % 8], Dense>,
                    >::on(|v| v.fours(), |s| s.pad()),
                    prod.view(),
                );
                let acc_vrf = contramap::<
                    VrfTensor<f32, C, Cluster, m![R # 256], m![Out % 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(&mut *device, acc.view());
                zip_with(
                    &mut *device,
                    ZipWith::<Out8<R, Out, C>>::on(|p, prev| p.add(prev)),
                    (partial.view(), &acc_vrf, acc.view_mut()),
                );
            }
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    acc.view(),
                    view::tile::<m![Out / 8], 1, m![R, Out / 8 = 1 #{!} (Out / 8), Out % 8], _>(
                        out.view_mut(),
                        blk,
                    ),
                ),
            );
        }
        view::relabel(out)
    }
}

/// Collapses `Streams` parallel residual streams per row using FP32 mixing weights `[R, Streams]`.
impl<R: AxisName, Streams: AxisName, Hidden: AxisName, C: M> Linear
    for (
        &HbmTensor<f32, C, m![R, Streams]>,
        &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        &(),
    )
{
    type Output = HbmTensor<bf16, C, m![R, Hidden]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256);
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(512));
        };
        type Tile<D, R, Hidden, C> = DmTensor<D, C, Cluster, m![R # 256], m![Hidden % 512]>;
        type ScalarDm<R, C> = DmTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>;
        type Order<Hidden> = Packets<m![Hidden % 512 / 8], m![Hidden % 8]>;

        let (weights, streams, ()) = self;
        let w_dm_all = contramap::<
            DmTensor<f32, C, Cluster, m![R # 256], m![Streams]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, weights);
        let w_pad_dm: DmTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]> = map(
            &mut *device,
            Map::<DmTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]>>::on(|v| v),
            view::pad::<m![Streams # 8], _>(w_dm_all.view()),
        );
        let w_pad = contramap::<HbmTensor<f32, C, m![R, Streams # 8]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &w_pad_dm,
        );
        let x_chunks = view::relabel::<
            HbmTensorView<'_, bf16, C, m![R, Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(streams.view());
        let mut out: HbmTensor<bf16, C, m![R, Hidden / 512, Hidden % 512]> = hbm();

        for chunk in 0..Hidden::SIZE / 512 {
            let w0_dm = contramap::<ScalarDm<R, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<m![Streams # 8], 1, m![R, Streams # 8 = 1 # 8], _>(w_pad.view(), 0),
            );
            let w0_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(&mut *device, w0_dm.view());
            let s0_view = view::tile::<
                m![Streams],
                1,
                m![R, Streams = 1 # Streams, Hidden / 512, Hidden % 512],
                _,
            >(x_chunks.clone(), 0);
            let x0_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![R, Streams = 1 # Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(s0_view, chunk),
            );
            let mut acc: Tile<f32, R, Hidden, C> = map(
                &mut *device,
                Map::<Tile<f32, R, Hidden, C>, Order<Hidden>>::on(|x| x.fp(|x| x.mul(&w0_vrf))),
                x0_tile.view(),
            );
            for stream in 1..Streams::SIZE {
                let w_dm = contramap::<ScalarDm<R, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<m![Streams # 8], 1, m![R, Streams # 8 = 1 # 8], _>(
                        w_pad.view(),
                        stream,
                    ),
                );
                let w_vrf = contramap::<
                    VrfTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(&mut *device, w_dm.view());
                let s_view = view::tile::<
                    m![Streams],
                    1,
                    m![R, Streams = 1 # Streams, Hidden / 512, Hidden % 512],
                    _,
                >(x_chunks.clone(), stream);
                let x_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<
                        m![Hidden / 512],
                        1,
                        m![R, Streams = 1 # Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                        _,
                    >(s_view, chunk),
                );
                let term: Tile<f32, R, Hidden, C> = map(
                    &mut *device,
                    Map::<Tile<f32, R, Hidden, C>, Order<Hidden>>::on(|x| x.fp(|x| x.mul(&w_vrf))),
                    x_tile.view(),
                );
                let acc_vrf = contramap::<
                    VrfTensor<f32, C, Cluster, m![R # 256], m![Hidden % 512]>,
                    { Transport::Direct(Tu::Sub) },
                    Order<Hidden>,
                    _,
                >(&mut *device, acc.view());
                zip_with(
                    &mut *device,
                    ZipWith::<Tile<f32, R, Hidden, C>>::on(|t, prev| t.add(prev)),
                    (term.view(), &acc_vrf, acc.view_mut()),
                );
            }
            let rounded: Tile<bf16, R, Hidden, C> = map(
                &mut *device,
                Map::<Tile<bf16, R, Hidden, C>, Order<Hidden>>::on(|v| v),
                acc.view(),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    rounded.view(),
                    view::tile::<
                        m![Hidden / 512],
                        1,
                        m![R, Hidden / 512 = 1 #{!} (Hidden / 512), Hidden % 512],
                        _,
                    >(out.view_mut(), chunk),
                ),
            );
        }
        view::relabel(out)
    }
}

/// Expands a sublayer branch `[R, Hidden]` via `post [R, Streams]` and mixes the `Streams` residual
/// copies through doubly-stochastic `comb [R, Streams, Streams]`.
impl<R: AxisName, Streams: AxisName, StreamCol: AxisName, Hidden: AxisName, C: M> Linear
    for (
        &HbmTensor<f32, C, m![R, Streams, StreamCol]>,
        &HbmTensor<bf16, C, m![R, Streams, Hidden]>,
        &(
            &HbmTensor<f32, C, m![R, Streams]>,
            &HbmTensor<bf16, C, m![R, Hidden]>,
        ),
    )
{
    type Output = HbmTensor<bf16, C, m![R, Streams, Hidden]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256 && Streams::SIZE == StreamCol::SIZE);
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(512));
        };
        type Tile<D, R, Hidden, C> = DmTensor<D, C, Cluster, m![R # 256], m![Hidden % 512]>;
        type ScalarDm<R, C> = DmTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>;
        type Order<Hidden> = Packets<m![Hidden % 512 / 8], m![Hidden % 8]>;

        let (comb, residual, &(post, branch)) = self;
        let post_dm_all = contramap::<
            DmTensor<f32, C, Cluster, m![R # 256], m![Streams]>,
            { Transport::Tdma },
            (),
            _,
        >(&mut *device, post);
        let post_pad_dm: DmTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]> = map(
            &mut *device,
            Map::<DmTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]>>::on(|v| v),
            view::pad::<m![Streams # 8], _>(post_dm_all.view()),
        );
        let post_pad = contramap::<HbmTensor<f32, C, m![R, Streams # 8]>, { Transport::Tdma }, (), _>(
            &mut *device,
            &post_pad_dm,
        );
        let mut comb_pad: HbmTensor<f32, C, m![R, Streams, StreamCol # 8]> = hbm();
        #[unroll]
        for s in 0..Streams::SIZE {
            let row_dm = contramap::<
                DmTensor<f32, C, Cluster, m![R # 256], m![StreamCol]>,
                { Transport::Tdma },
                (),
                _,
            >(
                &mut *device,
                view::tile::<m![Streams], 1, m![R, Streams = 1 # Streams, StreamCol], _>(
                    comb.view(),
                    s,
                ),
            );
            let row_pad: DmTensor<f32, C, Cluster, m![R # 256], m![StreamCol # 8]> = map(
                &mut *device,
                Map::<DmTensor<f32, C, Cluster, m![R # 256], m![StreamCol # 8]>>::on(|v| v),
                view::pad::<m![StreamCol # 8], _>(row_dm.view()),
            );
            contramap::<_, { Transport::Tdma }, (), _>(
                &mut *device,
                (
                    row_pad.view(),
                    view::tile::<m![Streams], 1, m![R, Streams = 1 #{!} Streams, StreamCol # 8], _>(
                        comb_pad.view_mut(),
                        s,
                    ),
                ),
            );
        }
        let res_chunks = view::relabel::<
            HbmTensorView<'_, bf16, C, m![R, Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(residual.view());
        let br_chunks = view::relabel::<
            HbmTensorView<'_, bf16, C, m![R, Hidden / 512, Hidden % 512]>,
            _,
        >(branch.view());
        let mut out: HbmTensor<bf16, C, m![R, Streams, Hidden / 512, Hidden % 512]> = hbm();

        for chunk in 0..Hidden::SIZE / 512 {
            let br_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![R, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(br_chunks.clone(), chunk),
            );
            for dst_s in 0..Streams::SIZE {
                let p_dm = contramap::<ScalarDm<R, C>, { Transport::Tdma }, (), _>(
                    &mut *device,
                    view::tile::<m![Streams # 8], 1, m![R, Streams # 8 = 1 # 8], _>(
                        post_pad.view(),
                        dst_s,
                    ),
                );
                let p_vrf = contramap::<
                    VrfTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>,
                    { Transport::Direct(Tu::Sub) },
                    (),
                    _,
                >(&mut *device, p_dm.view());
                let mut acc: Tile<f32, R, Hidden, C> = map(
                    &mut *device,
                    Map::<Tile<f32, R, Hidden, C>, Order<Hidden>>::on(|b| b.fp(|b| b.mul(&p_vrf))),
                    br_tile.view(),
                );
                for src_s in 0..Streams::SIZE {
                    let c_row = view::tile::<
                        m![Streams],
                        1,
                        m![R, Streams = 1 # Streams, StreamCol # 8],
                        _,
                    >(comb_pad.view(), src_s);
                    let c_dm = contramap::<ScalarDm<R, C>, { Transport::Tdma }, (), _>(
                        &mut *device,
                        view::tile::<
                            m![StreamCol # 8],
                            1,
                            m![R, Streams = 1 # Streams, StreamCol # 8 = 1 # 8],
                            _,
                        >(c_row, dst_s),
                    );
                    let c_vrf = contramap::<
                        VrfTensor<f32, C, Cluster, m![R # 256], m![1 # 8]>,
                        { Transport::Direct(Tu::Sub) },
                        (),
                        _,
                    >(&mut *device, c_dm.view());
                    let r_stream = view::tile::<
                        m![Streams],
                        1,
                        m![R, Streams = 1 # Streams, Hidden / 512, Hidden % 512],
                        _,
                    >(res_chunks.clone(), src_s);
                    let r_tile = contramap::<Tile<bf16, R, Hidden, C>, { Transport::Tdma }, (), _>(
                        &mut *device,
                        view::tile::<
                            m![Hidden / 512],
                            1,
                            m![
                                R,
                                Streams = 1 # Streams,
                                Hidden / 512 = 1 # (Hidden / 512),
                                Hidden % 512
                            ],
                            _,
                        >(r_stream, chunk),
                    );
                    let term: Tile<f32, R, Hidden, C> = map(
                        &mut *device,
                        Map::<Tile<f32, R, Hidden, C>, Order<Hidden>>::on(|r| {
                            r.fp(|r| r.mul(&c_vrf))
                        }),
                        r_tile.view(),
                    );
                    let acc_vrf = contramap::<
                        VrfTensor<f32, C, Cluster, m![R # 256], m![Hidden % 512]>,
                        { Transport::Direct(Tu::Sub) },
                        Order<Hidden>,
                        _,
                    >(&mut *device, acc.view());
                    zip_with(
                        &mut *device,
                        ZipWith::<Tile<f32, R, Hidden, C>>::on(|t, prev| t.add(prev)),
                        (term.view(), &acc_vrf, acc.view_mut()),
                    );
                }
                let rounded: Tile<bf16, R, Hidden, C> = map(
                    &mut *device,
                    Map::<Tile<bf16, R, Hidden, C>, Order<Hidden>>::on(|v| v),
                    acc.view(),
                );
                let out_s = view::tile::<
                    m![Streams],
                    1,
                    m![R, Streams = 1 #{!} Streams, Hidden / 512, Hidden % 512],
                    _,
                >(out.view_mut(), dst_s);
                contramap::<_, { Transport::Tdma }, (), _>(
                    &mut *device,
                    (
                        rounded.view(),
                        view::tile::<
                            m![Hidden / 512],
                            1,
                            m![
                                R,
                                Streams = 1 #{!} Streams,
                                Hidden / 512 = 1 #{!} (Hidden / 512),
                                Hidden % 512
                            ],
                            _,
                        >(out_s, chunk),
                    ),
                );
            }
        }
        view::relabel(out)
    }
}

/// Weighted per-(row, stream) scaled dot product `sum_d(h[r,s,d] * w[s,d] * k[r,s,d]) * Hidden^-0.5`.
impl<R: AxisName, Streams: AxisName, Hidden: AxisName, C: M> Linear
    for (
        &HbmTensor<f32, C, m![R, Streams, Hidden]>,
        &HbmTensor<f32, C, m![R, Streams, Hidden]>,
        &HbmTensor<f32, C, m![Streams, Hidden]>,
    )
{
    type Output = HbmTensor<f32, C, m![R, Streams]>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        const {
            assert!(R::SIZE <= 256);
            assert!(Streams::SIZE >= 2 && Streams::SIZE.is_multiple_of(2));
            assert!(Hidden::SIZE > 0 && Hidden::SIZE.is_multiple_of(512));
        };
        type STile<R, Streams, Hidden, C> =
            DmTensor<f32, C, Cluster, m![R # 256], m![Streams, Hidden % 512]>;
        type WTile<Streams, Hidden, C> =
            DmTensor<f32, C, Cluster, m![256], m![Streams, Hidden % 512]>;
        type StreamOut<R, Streams, C> = DmTensor<f32, C, Cluster, m![R # 256], m![Streams]>;
        type StreamPad<R, Streams, C> = DmTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]>;
        type SOrder<Streams, Hidden> = Packets<m![Streams, Hidden % 512 / 8], m![Hidden % 8]>;

        let (h, k, w) = self;
        let h_c = view::relabel::<
            HbmTensorView<'_, f32, C, m![R, Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(h.view());
        let k_c = view::relabel::<
            HbmTensorView<'_, f32, C, m![R, Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(k.view());
        let w_c = view::relabel::<
            HbmTensorView<'_, f32, C, m![Streams, Hidden / 512, Hidden % 512]>,
            _,
        >(w.view());
        let inv_sqrt_d = const {
            let x = Hidden::SIZE as f64;
            let mut y = x;
            let mut i = 0;
            while i < 16 {
                y = 0.5 * (y + x / y);
                i += 1;
            }
            (1.0 / y) as f32
        };

        let h0 = contramap::<STile<R, Streams, Hidden, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            view::tile::<
                m![Hidden / 512],
                1,
                m![R, Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                _,
            >(h_c.clone(), 0),
        );
        let k0 = contramap::<STile<R, Streams, Hidden, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            view::tile::<
                m![Hidden / 512],
                1,
                m![R, Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                _,
            >(k_c.clone(), 0),
        );
        let w0 = contramap::<WTile<Streams, Hidden, C>, { Transport::Tdma }, (), _>(
            &mut *device,
            view::tile::<
                m![Hidden / 512],
                1,
                m![Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                _,
            >(w_c.clone(), 0),
        );
        let w0_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![256], m![Streams, Hidden % 512]>,
            { Transport::Direct(Tu::Sub) },
            SOrder<Streams, Hidden>,
            _,
        >(&mut *device, w0.view());
        let w0_vrf: VrfTensor<f32, C, Cluster, m![R # 256], m![Streams, Hidden % 512]> =
            view::relabel(w0_vrf);
        let hw0: STile<R, Streams, Hidden, C> = map(
            &mut *device,
            Map::<STile<R, Streams, Hidden, C>, SOrder<Streams, Hidden>>::on(|x| {
                x.fp(|x| x.mul(&w0_vrf))
            }),
            h0.view(),
        );
        let k0_vrf = contramap::<
            VrfTensor<f32, C, Cluster, m![R # 256], m![Streams, Hidden % 512]>,
            { Transport::Direct(Tu::Sub) },
            SOrder<Streams, Hidden>,
            _,
        >(&mut *device, k0.view());
        let prod0 = zip_with(
            &mut *device,
            ZipWith::<STile<R, Streams, Hidden, C>>::on(|a, b| a.mul(b)),
            (hw0.view(), &k0_vrf),
        );
        let acc0: StreamOut<R, Streams, C> = reduce(
            &mut *device,
            Reduce::<
                { ReduceOp::Sum },
                StreamOut<R, Streams, C>,
                Along<Hidden, SOrder<Streams, Hidden>, m![Streams], Dense>,
            >::on(|v| v.fours(), |sum| sum.pad()),
            prod0.view(),
        );
        let mut acc: StreamPad<R, Streams, C> = contramap::<_, { Transport::Tdma }, (), _>(
            &mut *device,
            view::pad::<m![Streams # 8], _>(acc0.view()),
        );
        for chunk in 1..Hidden::SIZE / 512 {
            let ht = contramap::<STile<R, Streams, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![R, Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(h_c.clone(), chunk),
            );
            let kt = contramap::<STile<R, Streams, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![R, Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(k_c.clone(), chunk),
            );
            let wt = contramap::<WTile<Streams, Hidden, C>, { Transport::Tdma }, (), _>(
                &mut *device,
                view::tile::<
                    m![Hidden / 512],
                    1,
                    m![Streams, Hidden / 512 = 1 # (Hidden / 512), Hidden % 512],
                    _,
                >(w_c.clone(), chunk),
            );
            let w_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![256], m![Streams, Hidden % 512]>,
                { Transport::Direct(Tu::Sub) },
                SOrder<Streams, Hidden>,
                _,
            >(&mut *device, wt.view());
            let w_vrf: VrfTensor<f32, C, Cluster, m![R # 256], m![Streams, Hidden % 512]> =
                view::relabel(w_vrf);
            let hw: STile<R, Streams, Hidden, C> = map(
                &mut *device,
                Map::<STile<R, Streams, Hidden, C>, SOrder<Streams, Hidden>>::on(|x| {
                    x.fp(|x| x.mul(&w_vrf))
                }),
                ht.view(),
            );
            let kt_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![R # 256], m![Streams, Hidden % 512]>,
                { Transport::Direct(Tu::Sub) },
                SOrder<Streams, Hidden>,
                _,
            >(&mut *device, kt.view());
            let prod = zip_with(
                &mut *device,
                ZipWith::<STile<R, Streams, Hidden, C>>::on(|a, b| a.mul(b)),
                (hw.view(), &kt_vrf),
            );
            let partial: StreamOut<R, Streams, C> = reduce(
                &mut *device,
                Reduce::<
                    { ReduceOp::Sum },
                    StreamOut<R, Streams, C>,
                    Along<Hidden, SOrder<Streams, Hidden>, m![Streams], Dense>,
                >::on(|v| v.fours(), |sum| sum.pad()),
                prod.view(),
            );
            let acc_vrf = contramap::<
                VrfTensor<f32, C, Cluster, m![R # 256], m![Streams # 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(&mut *device, acc.view());
            zip_with(
                &mut *device,
                ZipWith::<StreamPad<R, Streams, C>>::on(|p, prev| p.add(prev)),
                (
                    view::pad::<m![Streams # 8], _>(partial.view()),
                    &acc_vrf,
                    acc.view_mut(),
                ),
            );
        }
        let scaled: StreamPad<R, Streams, C> = map(
            &mut *device,
            Map::<StreamPad<R, Streams, C>, Packets<m![1], m![Streams # 8]>>::on(|v| {
                v.fp(|v| v.mul(inv_sqrt_d))
            }),
            acc.view(),
        );
        let mut out: HbmTensor<f32, C, m![R, Streams]> = hbm();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (scaled.view().unpad::<m![Streams]>(), out.view_mut()),
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::functional::normalization::tests::random;
    use crate::modules::linear;
    use crate::tensor::{Chip, Parameter, Weight, live::Rows};
    use crate::tests::DEVICE;
    use furiosa_opt_std::runtime::launch;

    axes![Samples = 640, Hidden = 2048, Text = 3840, Wide = 12288];

    #[device(chip = 1)]
    fn project<I: AxisName, O: AxisName, R: AxisName>(
        device: &mut Device,
        linear: &linear::Linear<Weight<I, O>>,
        input: &HbmTensor<bf16, Chip, m![R, I]>,
    ) -> HbmTensor<bf16, Chip, m![R, O]> {
        let mut output = HbmTensor::new();
        linear.forward(device, (input, &mut output));
        output
    }

    #[device(chip = 1)]
    fn project_one<I: AxisName, O: AxisName>(
        device: &mut Device,
        linear: &linear::Linear<HbmTensor<bf16, Chip, m![O, I]>>,
        input: &HbmTensor<bf16, Chip, m![I]>,
    ) -> HbmTensor<bf16, Chip, m![O]> {
        linear.forward(device, input)
    }

    /// Every output is the row's FP64 product, within its rounding to BF16.
    fn check(got: &[bf16], inputs: &[bf16], weight: &[bf16], width: usize) {
        let columns = weight.len() / width;
        for (row, input) in inputs.chunks_exact(width).enumerate() {
            for (column, weight) in weight.chunks_exact(width).enumerate().step_by(37) {
                let expected: f64 = (input.iter().zip(weight))
                    .map(|(x, w)| f64::from(x.to_f32()) * f64::from(w.to_f32()))
                    .sum();
                let got = f64::from(got[row * columns + column].to_f32());
                assert!(
                    (got - expected).abs() <= expected.abs() / 256.0 + 0.01,
                    "row {row} column {column}: {got} vs {expected}"
                );
            }
        }
    }

    async fn rows_match<I: AxisName, O: AxisName, R: AxisName>() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = random(O::SIZE * I::SIZE, 0x9e37_79b9_7f4a_7c15);
        let inputs = random(R::SIZE * I::SIZE, 0x2545_f491_4f6c_dd1d);
        let linear = linear::Linear::new(
            Parameter::new(
                HostTensor::<bf16, m![O, I]>::from_vec(weight.clone())
                    .to_hbm::<Chip, m![O, I]>(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
            (),
        );
        let input = HostTensor::<bf16, m![R, I]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![R, I]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project, (&mut device, &linear, &input))
            .await
            .unwrap()
            .to_host::<m![R, O]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&output, &inputs, &weight, I::SIZE);
    }

    /// Rows of a resident matrix, and of one whose block takes several tiles.
    #[tokio::test(flavor = "current_thread")]
    async fn rows_match_the_product() {
        rows_match::<Samples, Text, Rows<512>>().await;
        rows_match::<Hidden, Wide, Rows<128>>().await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn one_row_matches_the_product() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(Topology { chips: 1, pes: 8 });
        let weight = random(Text::SIZE * Hidden::SIZE, 0x9e37_79b9_7f4a_7c15);
        let inputs = random(Hidden::SIZE, 0x2545_f491_4f6c_dd1d);
        let linear = linear::Linear::new(
            HostTensor::<bf16, m![Text, Hidden]>::from_vec(weight.clone())
                .to_hbm::<Chip, m![Text, Hidden]>(&mut device.pdma)
                .await
                .unwrap(),
            (),
        );
        let input = HostTensor::<bf16, m![Hidden]>::from_vec(inputs.clone())
            .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(project_one, (&mut device, &linear, &input))
            .await
            .unwrap()
            .to_host::<m![Text]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check(&output, &inputs, &weight, Hidden::SIZE);
    }
}
