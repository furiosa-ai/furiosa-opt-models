//! SwiGLU of gate/up rows held in HBM, a tile of rows at a time.
//!
//! - A tile puts half of its rows on each cluster, and a row on the slices that leaves it, each
//!   slice one contiguous part of the row's features.
//! - Every row, and a prefix of row blocks, go in tiles of 256 rows (128 for a 128-row envelope):
//!   a row is a slice pair, so every transfer moves kilobyte runs.
//! - Live rows go in bands of 64 rows, the rows a projection writes at a time: a row is on eight
//!   slices, and only the bands that hold live rows move.
//! - The gate's SiLU rounds to BF16 before it multiplies the up half, as for rows on chip.
//! - The next tile arrives while the current one computes, and a tile's product is stored while the
//!   next tile computes.

use super::{GateUp, Term};
use crate::functional::activation::Swiglu;
use crate::functional::shape::Tiles;
use crate::primitives::order::Packets;
use crate::primitives::stage::Stash;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::{Live, Rows};
use crate::tensor::{Chip, dm, prelude::*, view};
use core::marker::PhantomData;

/// Rows of a band, which a projection writes at a time.
const BAND: usize = 64;

/// The rows of a tile of whole envelopes: 256, or 128 when the rows come in no blocks of 256.
#[derive(Clone, Debug)]
pub(crate) struct RowBlock<R>(PhantomData<R>);

impl<R: AxisName> AxisName for RowBlock<R> {
    const NAME: Ident = Ident::new("RowBlock");
    const SIZE: usize = if R::SIZE.is_multiple_of(256) {
        256
    } else {
        assert!(R::SIZE.is_multiple_of(128), "rows come in blocks of 128");
        128
    };
}

/// The rows of one tile, both clusters': the rows of `U`.
#[derive(Clone, Debug)]
pub(crate) struct GateTile<R, U>(PhantomData<(R, U)>);

impl<R: AxisName, U: AxisName> AxisName for GateTile<R, U> {
    const NAME: Ident = Ident::new("GateTile");
    const SIZE: usize = {
        assert!(R::SIZE.is_multiple_of(U::SIZE), "rows come in whole tiles");
        U::SIZE
    };
}

type T<R, U> = Symbol<GateTile<R, U>>;
/// The tiles of the rows, in row order.
type Ts<R, U> = Symbol<Tiles<R, GateTile<R, U>>>;
/// Rows a cluster holds of a tile.
type H<R, U> = m![{ T<R, U> } / 2];
/// Features of a row one slice holds: the slices of a cluster spread over its half of the rows.
type F<I, R, U> = m![I / (512 / ({ T<R, U> }))];

type Cluster<R, U> = m![{ T<R, U> } / ({ H<R, U> })];
type Slices<I, R, U> = m![{ T<R, U> } % ({ H<R, U> }), I / ({ F<I, R, U> })];
/// One part of one row's features.
type Part<I, R, U, Chips = Chip> =
    DmTensor<bf16, Chips, Cluster<R, U>, Slices<I, R, U>, m![I % ({ F<I, R, U> })]>;

/// Packed gate/up rows as their tiles.
type Tiled<'a, I, R, U, Chips> =
    HbmTensorView<'a, bf16, Chips, m![{ Ts<R, U> }, { T<R, U> }, Term, I]>;

/// `bf16(bf16(silu(gate)) * up)` of every row of `input` into `output`.
impl<I: AxisName, R: AxisName, Chips: M> Swiglu
    for (
        &HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &mut HbmTensor<bf16, Chips, m![R, I]>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (input, output) = self;
        let tiles = <Ts<R, RowBlock<R>> as M>::SIZE;
        let rows = GateTile::<R, RowBlock<R>>::tiled::<I, Chips>(input);
        // Gate and up halves of the two tiles in flight.
        let (mut gate, mut up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (dm(), dm());
        let (mut next_gate, mut next_up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (dm(), dm());
        let mut kept: Part<I, R, RowBlock<R>, Chips> = dm();
        let mut held: Part<I, R, RowBlock<R>, Chips> = dm();
        GateTile::load(device, &rows, 0, (&mut gate, &mut up));
        if const { <Ts<R, RowBlock<R>> as M>::SIZE > 1 } {
            GateTile::load(device, &rows, 1, (&mut next_gate, &mut next_up));
        }
        // Tile t computes while tile t + 1 is written and tile t - 1 is stored.
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            GateTile::multiply(device, (&gate, &up), &mut kept);
            GateTile::load(device, &rows, (at + 2).min(tiles - 1), (&mut gate, &mut up));
            GateTile::store(device, &kept, output, at);
            GateTile::multiply(device, (&next_gate, &next_up), &mut held);
            GateTile::load(
                device,
                &rows,
                (at + 3).min(tiles - 1),
                (&mut next_gate, &mut next_up),
            );
            GateTile::store(device, &held, output, at + 1);
        }
        if const { <Ts<R, RowBlock<R>> as M>::SIZE % 2 == 1 } {
            GateTile::multiply(device, (&gate, &up), &mut kept);
            GateTile::store(device, &kept, output, tiles - 1);
        }
    }
}

/// `bf16(bf16(silu(gate)) * up)` of the tiles of `input` that hold the live rows `live`, into the
/// same tiles of `output`; the later tiles are left as they were.
impl<I: AxisName, R: AxisName, Chips: M, Capacity: AxisName> Swiglu
    for (
        &HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
        &mut HbmTensor<bf16, Chips, m![R, I]>,
        Live<(), Capacity>,
    )
{
    type Output = ();

    #[inline(always)]
    fn forward(self, device: &mut Device) {
        let (input, output, live) = self;
        const {
            assert!(
                R::SIZE.is_multiple_of(2 * BAND),
                "rows come in pairs of bands"
            );
        }
        let tiles = live.rows().div_ceil(<T<R, Rows<BAND>> as M>::SIZE);
        let rows = GateTile::<R, Rows<BAND>>::tiled::<I, Chips>(input);
        let (mut gate, mut up): (Part<I, R, Rows<BAND>, Chips>, Part<I, R, Rows<BAND>, Chips>) =
            (dm(), dm());
        let mut kept: Part<I, R, Rows<BAND>, Chips> = dm();
        // Tile t computes while tile t + 1 is written.
        GateTile::load(device, &rows, 0, (&mut gate, &mut up));
        for at in 0..tiles {
            GateTile::multiply(device, (&gate, &up), &mut kept);
            GateTile::load(device, &rows, (at + 1).min(tiles - 1), (&mut gate, &mut up));
            GateTile::store(device, &kept, output, at);
        }
    }
}

/// `bf16(bf16(silu(gate)) * up)` over a checked 256-row-block prefix. The allocation's
/// tile geometry stays fixed, and the destination outside the returned interval is untouched.
impl<I: AxisName, R: AxisName, B: AxisName, Chips: M> Swiglu
    for (
        &Live<&HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>, R, B>,
        &mut HbmTensor<bf16, Chips, m![R, I]>,
    )
{
    type Output = Live<(), R>;

    #[inline(always)]
    fn forward(self, device: &mut Device) -> Self::Output {
        let (input, output) = self;
        const {
            assert!(B::SIZE == 256, "HBM SwiGLU prefixes use 256-row blocks");
            assert!(GateTile::<R, RowBlock<R>>::SIZE == B::SIZE);
        }
        let tiles = input.blocks();
        if tiles == 0 {
            return input.interval();
        }
        let rows = view::relabel::<
            HbmTensorView<_, Chips, m![{ Ts<R, RowBlock<R>> }, { T<R, RowBlock<R>> }, Term, I]>,
            _,
        >(input.value().view());
        let (mut gate, mut up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (dm(), dm());
        let (mut next_gate, mut next_up): (
            Part<I, R, RowBlock<R>, Chips>,
            Part<I, R, RowBlock<R>, Chips>,
        ) = (dm(), dm());
        let mut kept: Part<I, R, RowBlock<R>, Chips> = dm();
        let mut held: Part<I, R, RowBlock<R>, Chips> = dm();
        GateTile::<R, RowBlock<R>>::load::<I, Chips>(device, &rows, 0, (&mut gate, &mut up));
        if tiles > 1 {
            GateTile::<R, RowBlock<R>>::load::<I, Chips>(
                device,
                &rows,
                1,
                (&mut next_gate, &mut next_up),
            );
        }
        for pair in 0..tiles / 2 {
            let at = 2 * pair;
            GateTile::<R, RowBlock<R>>::multiply::<I, Chips>(device, (&gate, &up), &mut kept);
            if at + 2 < tiles {
                GateTile::<R, RowBlock<R>>::load::<I, Chips>(
                    device,
                    &rows,
                    at + 2,
                    (&mut gate, &mut up),
                );
            }
            GateTile::<R, RowBlock<R>>::store::<I, Chips>(device, &kept, output, at);
            GateTile::<R, RowBlock<R>>::multiply::<I, Chips>(
                device,
                (&next_gate, &next_up),
                &mut held,
            );
            if at + 3 < tiles {
                GateTile::<R, RowBlock<R>>::load::<I, Chips>(
                    device,
                    &rows,
                    at + 3,
                    (&mut next_gate, &mut next_up),
                );
            }
            GateTile::<R, RowBlock<R>>::store::<I, Chips>(device, &held, output, at + 1);
        }
        if tiles % 2 == 1 {
            GateTile::<R, RowBlock<R>>::multiply::<I, Chips>(device, (&gate, &up), &mut kept);
            GateTile::<R, RowBlock<R>>::store::<I, Chips>(device, &kept, output, tiles - 1);
        }
        input.interval()
    }
}

impl<R: AxisName, U: AxisName> GateTile<R, U> {
    /// The packed gate/up rows of `input` as their tiles.
    #[inline(always)]
    fn tiled<I: AxisName, Chips: M>(
        input: &HbmTensor<bf16, Chips, m![R, { Symbol<GateUp<I>> }]>,
    ) -> Tiled<'_, I, R, U, Chips> {
        view::relabel::<HbmTensorView<_, Chips, m![{ Ts<R, U> }, { T<R, U> }, Term, I]>, _>(
            input.view(),
        )
    }

    /// Writes the gate and up halves of tile `at` of `rows` to `gate` and `up`.
    #[inline(always)]
    fn load<I: AxisName, Chips: M>(
        device: &mut Device,
        rows: &Tiled<'_, I, R, U, Chips>,
        at: usize,
        (gate, up): (&mut Part<I, R, U, Chips>, &mut Part<I, R, U, Chips>),
    ) {
        const { assert!(I::SIZE.is_multiple_of(64 * 512 / U::SIZE)) };
        let tile = view::tile::<
            m![{ Ts<R, U> }],
            1,
            m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term, I],
            _,
        >(rows.clone(), at);
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Term],
                    1,
                    m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term = 1 # 2, I],
                    _,
                >(tile.clone(), 0),
                gate.view_mut(),
            ),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                view::tile::<
                    m![Term],
                    1,
                    m![{ Ts<R, U> } = 1 # ({ Ts<R, U> }), { T<R, U> }, Term = 1 # 2, I],
                    _,
                >(tile, 1),
                up.view_mut(),
            ),
        );
    }

    /// `bf16(bf16(silu(gate)) * up)` of one tile's halves into `product`.
    #[inline(always)]
    fn multiply<I: AxisName, Chips: M>(
        device: &mut Device,
        (gate, up): (&Part<I, R, U, Chips>, &Part<I, R, U, Chips>),
        product: &mut Part<I, R, U, Chips>,
    ) {
        let activated = map(
            &mut *device,
            Map::<Part<I, R, U, Chips>, Packets<m![I % ({ F<I, R, U> }) / 8], m![I % 8]>>::fours(
                |x| x.stash().sigmoid().mul(Stash),
            ),
            gate.view(),
        );
        zip_with(
            device,
            ZipWith::<
                Part<I, R, U, Chips>,
                Interleave<m![I % ({ F<I, R, U> }) / 64], m![I % 64 / 8]>,
            >::on(|pair| pair.zip_mul()),
            (activated.view(), up.view(), product.view_mut()),
        );
    }

    /// Stores `product` as tile `at` of `output`.
    #[inline(always)]
    fn store<I: AxisName, Chips: M>(
        device: &mut Device,
        product: &Part<I, R, U, Chips>,
        output: &mut HbmTensor<bf16, Chips, m![R, I]>,
        at: usize,
    ) {
        let rows = view::relabel::<HbmTensorViewMut<_, Chips, m![{ Ts<R, U> }, { T<R, U> }, I]>, _>(
            output.view_mut(),
        );
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                product.view(),
                view::tile::<
                    m![{ Ts<R, U> }],
                    1,
                    m![{ Ts<R, U> } = 1 #{!} ({ Ts<R, U> }), { T<R, U> }, I],
                    _,
                >(rows, at),
            ),
        );
    }
}
