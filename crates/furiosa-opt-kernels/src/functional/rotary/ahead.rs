//! Prefetch rotary coefficient rows alongside the Q/K tiles that consume them.

use super::{CoefficientRows, Lines, OutputHalf, Rotate, Rotation, Row, TileCoefficients, tiles};
use crate::primitives::order::Packets;
use crate::primitives::{Transport, contramap};
use crate::tensor::{dm, live::Live, prelude::*, view};

type LandedTable<Width, Head, Chips> = DmTensor<
    bf16,
    Chips,
    tiles::Half<Width, Head>,
    tiles::Slices<Width, Head>,
    m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> }],
>;

/// The live query and key rows turned into `output`, each tile landing while the one before turns.
impl<Head: AxisName, Width: AxisName, R: AxisName, Chips: M> Rotate<Live<(), R>>
    for (
        Live<
            (
                &HbmTensor<bf16, Chips, m![R, Width]>,
                &HbmTensor<bf16, Chips, m![R, Width]>,
            ),
            R,
        >,
        &Rotation<Head, Chips, R>,
        (
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
            &mut HbmTensor<bf16, Chips, m![R, Width]>,
        ),
    )
{
    #[inline(always)]
    fn execute(self, device: &mut Device) -> Live<(), R> {
        let (input, rotation, output) = self;
        type Tile<W, H, C> = tiles::Tile<bf16, W, H, C, tiles::Rows<W, H>>;
        type Landing<W, H, C> = (
            (Tile<W, H, C>, Tile<W, H, C>),
            (LandedTable<W, H, C>, LandedTable<W, H, C>),
        );
        let interval = input.with(());
        let (first_tile, count) = interval.groups::<tiles::Strip<Width, Head>>();
        if count == 0 {
            return interval;
        }
        let (query, key) = *input.value();
        let table = |device: &mut Device,
                     coefficients: &CoefficientRows<R, Head, Chips>,
                     at: usize,
                     landed: &mut LandedTable<Width, Head, Chips>| {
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
            tiles::Layout::<R, Width, Head, Chips>::stage(query, device, at, &mut landing.0.0);
            tiles::Layout::<R, Width, Head, Chips>::stage(key, device, at, &mut landing.0.1);
            table(device, &rotation.low, at, &mut landing.1.0);
            table(device, &rotation.high, at, &mut landing.1.1);
        };
        let operand = |device: &mut Device,
                       landed: &LandedTable<Width, Head, Chips>|
         -> TileCoefficients<Width, Head, Chips> {
            type Order<Width, Head> = Packets<
                m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 8],
                m![{ Symbol<Row<Head>> } % 8],
                m![{ Symbol<Row<Head>> } % 8],
                m![{ Lines<Width, Head> }, OutputHalf, { Symbol<Row<Head>> } / 16],
                m![{ Symbol<Row<Head>> } % 16],
            >;
            contramap::<
                TileCoefficients<Width, Head, Chips>,
                { Transport::Direct(Tu::Sub) },
                Order<Width, Head>,
                _,
            >(device, landed.view())
        };
        let rotate =
            |device: &mut Device,
             landing: &Landing<Width, Head, Chips>,
             outputs: &mut (Tile<Width, Head, Chips>, Tile<Width, Head, Chips>)| {
                let coefficients = (operand(device, &landing.1.0), operand(device, &landing.1.1));
                Rotation::<Head, Chips, R>::apply(
                    device,
                    &landing.0.0,
                    &coefficients,
                    &mut outputs.0,
                );
                Rotation::<Head, Chips, R>::apply(
                    device,
                    &landing.0.1,
                    &coefficients,
                    &mut outputs.1,
                );
            };
        let (rotated_query, rotated_key) = output;
        let mut store = |device: &mut Device,
                         rotated: &(Tile<Width, Head, Chips>, Tile<Width, Head, Chips>),
                         at: usize| {
            tiles::Layout::<R, Width, Head, Chips>::store(rotated_query, device, &rotated.0, at);
            tiles::Layout::<R, Width, Head, Chips>::store(rotated_key, device, &rotated.1, at);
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
            rotate(device, &first, &mut kept);
            land(device, first_tile + (at + 2).min(count - 1), &mut first);
            store(device, &kept, first_tile + at);
            rotate(device, &second, &mut held);
            land(device, first_tile + (at + 3).min(count - 1), &mut second);
            store(device, &held, first_tile + at + 1);
        }
        if count % 2 == 1 {
            rotate(device, &first, &mut kept);
            store(device, &kept, first_tile + count - 1);
        }
        interval
    }
}
