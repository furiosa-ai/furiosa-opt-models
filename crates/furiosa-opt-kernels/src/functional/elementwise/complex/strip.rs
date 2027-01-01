//! Products of the heads of rows in HBM, a tile of rows at a time.

use super::{Coefficients, InputHalf, OutputHalf, Row, Sixteens};
use crate::functional::attention::full::heads::tiles::{self, Strip};
use crate::functional::elementwise::Mul;
use crate::primitives::order::Interleaved;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::{dm, hbm, live::Live, prelude::*, view};

type Lines<Width, Head> = m![{ tiles::T<Width, Head> } % ({ tiles::D<Width, Head> })];
type TileCoefficients<Width, Head, Chips> = VrfTensor<
    f32,
    Chips,
    tiles::Half<Width, Head>,
    tiles::Slices<Width, Head>,
    m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
>;
type Landed<Width, Head, Chips> = DmTensor<
    bf16,
    Chips,
    tiles::Half<Width, Head>,
    tiles::Slices<Width, Head>,
    m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
>;

/// The heads of rows in HBM, each row times its own coefficients.
impl<R: AxisName, Width: AxisName, Head: AxisName, Chips: M> Mul
    for (
        &HbmTensor<bf16, Chips, m![R, Width]>,
        [&Coefficients<R, Head, Chips>; 2],
    )
{
    type Output = HbmTensor<bf16, Chips, m![R, Width]>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, coefficients) = self;
        let mut output = hbm();
        Strip::<Width, Head>::product(
            device,
            coefficients,
            |device, at, tile| Strip::stage(device, input, at, tile),
            |device, tile, at| Strip::store(device, tile, &mut output, at),
        );
        output
    }
}

/// The heads of head-major rows in HBM, each row times its own coefficients.
impl<R: AxisName, Width: AxisName, Head: AxisName, Chips: M> Mul
    for (
        &tiles::Major<R, Width, Head, Chips>,
        [&Coefficients<R, Head, Chips>; 2],
    )
{
    type Output = tiles::Major<R, Width, Head, Chips>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, coefficients) = self;
        let mut output = hbm();
        Strip::<Width, Head>::product(
            device,
            coefficients,
            |device, at, tile| Strip::stage_columns(device, input, at, tile),
            |device, tile, at| Strip::store_columns(device, tile, &mut output, at),
        );
        output
    }
}

/// The live query and key rows times their coefficients, written to the last operand: each tile
/// lands while the one before it is multiplied. The rows outside the live tiles keep their values.
impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M> Mul
    for (
        Live<
            (
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            R,
        >,
        [&Coefficients<R, Head, Chips>; 2],
        (
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
        ),
    )
{
    type Output = Live<(), R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, [low, high], output) = self;
        type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
        type Landing<W, H, C> = (
            (Tile<W, H, C>, Tile<W, H, C>),
            (Landed<W, H, C>, Landed<W, H, C>),
        );
        let interval = input.with(());
        let (first_tile, count) = interval.groups::<Strip<Width, Head>>();
        if count == 0 {
            return interval;
        }
        let (query, key) = *input.value();
        let table = |device: &mut Device,
                     coefficients: &Coefficients<R, Head, Chips>,
                     at: usize,
                     landed: &mut Landed<Width, Head, Chips>| {
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    view::tile::<
                        m![{ tiles::S<R, Width, Head> }],
                        1,
                        m![{ tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }), { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
                        _,
                    >(
                        view::relabel::<
                            HbmTensorView<
                                _,
                                Chips,
                                m![{ tiles::S<R, Width, Head> }, { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
                            >,
                            _,
                        >(coefficients.view()),
                        at,
                    ),
                    landed.view_mut(),
                ),
            );
        };
        let land = |device: &mut Device, at: usize, landing: &mut Landing<Width, Head, Chips>| {
            Strip::<Width, Head>::stage(device, query, at, &mut landing.0.0);
            Strip::<Width, Head>::stage(device, key, at, &mut landing.0.1);
            table(device, low, at, &mut landing.1.0);
            table(device, high, at, &mut landing.1.1);
        };
        let multiply =
            |device: &mut Device,
             landing: &Landing<Width, Head, Chips>,
             outputs: &mut (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>)| {
                let coefficients = (
                    Strip::<Width, Head>::registers(device, &landing.1.0),
                    Strip::<Width, Head>::registers(device, &landing.1.1),
                );
                Strip::<Width, Head>::multiply(device, &landing.0.0, &coefficients, &mut outputs.0);
                Strip::<Width, Head>::multiply(device, &landing.0.1, &coefficients, &mut outputs.1);
            };
        let (rotated_query, rotated_key) = output;
        let mut store = |device: &mut Device,
                         rotated: &(Tile<Width, Head, Chips>, Tile<Width, Head, Chips>),
                         at: usize| {
            Strip::<Width, Head>::store(device, &rotated.0, rotated_query, at);
            Strip::<Width, Head>::store(device, &rotated.1, rotated_key, at);
        };
        let mut first: Landing<Width, Head, Chips> = ((dm(), dm()), (dm(), dm()));
        let mut second: Landing<Width, Head, Chips> = ((dm(), dm()), (dm(), dm()));
        let mut kept: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) = (dm(), dm());
        let mut held: (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>) = (dm(), dm());
        land(device, first_tile, &mut first);
        if count > 1 {
            land(device, first_tile + 1, &mut second);
        }
        for pair in 0..count / 2 {
            let at = 2 * pair;
            multiply(device, &first, &mut kept);
            land(device, first_tile + (at + 2).min(count - 1), &mut first);
            store(device, &kept, first_tile + at);
            multiply(device, &second, &mut held);
            land(device, first_tile + (at + 3).min(count - 1), &mut second);
            store(device, &held, first_tile + at + 1);
        }
        if count % 2 == 1 {
            multiply(device, &first, &mut kept);
            store(device, &kept, first_tile + count - 1);
        }
        interval
    }
}

impl<Width: AxisName, Head: AxisName> Strip<Width, Head> {
    /// The heads of every tile from `stage`, times their rows' coefficients, to `store`.
    #[inline(always)]
    fn product<R: AxisName, Chips: M, Q: Cells>(
        device: &mut Device,
        coefficients: [&Coefficients<R, Head, Chips>; 2],
        stage: impl Fn(&mut Device, usize, &mut tiles::Tile<bf16, Width, Head, Chips, Q>),
        store: impl FnMut(&mut Device, &tiles::Tile<bf16, Width, Head, Chips, Q>, usize),
    ) {
        Self::sweep(
            device,
            stage,
            |device, rows, at, output| {
                let coefficients = Self::coefficients(device, coefficients, at);
                Self::multiply(device, rows, &coefficients, output);
            },
            store,
            Live::<(), R>::all(),
        );
    }

    /// The coefficients `(low, high)` of tile `at`'s rows.
    #[inline(always)]
    fn coefficients<R: AxisName, Chips: M>(
        device: &mut Device,
        [low, high]: [&Coefficients<R, Head, Chips>; 2],
        at: usize,
    ) -> (
        TileCoefficients<Width, Head, Chips>,
        TileCoefficients<Width, Head, Chips>,
    ) {
        let rows = |device: &mut Device, table: &Coefficients<R, Head, Chips>| {
            let rows = view::relabel::<
                HbmTensorView<
                    _,
                    Chips,
                    m![ { tiles::S<R, Width, Head> }, { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } ],
                >,
                _,
            >(table.view());
            let in_dm = contramap::<Landed<Width, Head, Chips>, { Transport::Tdma }, (), _>(
                device,
                view::tile::<
                    m![{ tiles::S<R, Width, Head> }],
                    1,
                    m![ { tiles::S<R, Width, Head> } = 1 # ({ tiles::S<R, Width, Head> }), { tiles::T<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } ],
                    _,
                >(rows, at),
            );
            Self::registers(device, &in_dm)
        };
        (rows(device, low), rows(device, high))
    }

    /// One input half's coefficients of a tile's rows, in the registers.
    #[inline(always)]
    fn registers<Chips: M>(
        device: &mut Device,
        landed: &Landed<Width, Head, Chips>,
    ) -> TileCoefficients<Width, Head, Chips> {
        contramap::<
            TileCoefficients<Width, Head, Chips>,
            { Transport::Direct(Tu::Sub) },
            Sixteens<m![{ Lines<Width, Head> }, OutputHalf], Symbol<Row<Head>>>,
            _,
        >(device, landed.view())
    }

    /// One tile's heads times its rows' coefficients `(low, high)`.
    #[inline(always)]
    fn multiply<Chips: M, Q: Cells>(
        device: &mut Device,
        rows: &tiles::Tile<bf16, Width, Head, Chips, Q>,
        (low, high): &(
            TileCoefficients<Width, Head, Chips>,
            TileCoefficients<Width, Head, Chips>,
        ),
        output: &mut tiles::Tile<bf16, Width, Head, Chips, Q>,
    ) {
        let halves = view::relabel::<
            DmTensorView<
                _,
                Chips,
                tiles::Half<Width, Head>,
                tiles::Slices<Width, Head>,
                m![{ Q }, InputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(rows.view());
        let rotated = view::relabel::<
            DmTensorViewMut<
                _,
                Chips,
                tiles::Half<Width, Head>,
                tiles::Slices<Width, Head>,
                m![{ Q }, OutputHalf, { Symbol<Row<Head>> }],
            >,
            _,
        >(output.view_mut());
        zip_with(
            device,
            ZipWith::<
                DmTensor<
                    bf16,
                    Chips,
                    tiles::Half<Width, Head>,
                    tiles::Slices<Width, Head>,
                    m![{ Q }, OutputHalf, { Symbol<Row<Head>> }],
                >,
                Interleave<
                    m![{ Q }, OutputHalf],
                    m![{ Symbol<Row<Head>> } / 16],
                    16,
                    InputHalf,
                    Interleaved<OutputHalf>,
                >,
            >::on(|halves| halves.mul(low, ()).mul1((), high).zip_add()),
            (halves.clone(), halves, rotated),
        );
    }
}
