//! Heads rotated where they lie in data memory.

use super::{OutputHalf, Rotary, Row};
use crate::Module;
use crate::functional::elementwise::{complex::Coefficients, mul};
use crate::primitives::{Transport, contramap};
use crate::tensor::{layout::AxisFactor, prelude::*, view};

/// Rows of whole heads turned by row tile `index` of the coefficient tables, modulo the tiles they
/// hold.
impl<Head: AxisName, Chips: M, C: M, S: Cells, Rows: AxisFactor + Cells, Cap: AxisName>
    Module<(
        &DmTensor<bf16, Chips, C, S, m![{ Rows }, Head]>,
        &Coefficients<Cap, Head, Chips>,
        &Coefficients<Cap, Head, Chips>,
        usize,
    )> for Rotary<Head, Head, bf16, Chips>
{
    type Output = DmTensor<bf16, Chips, C, S, m![{ Rows }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, low, high, index): (
            &DmTensor<bf16, Chips, C, S, m![{ Rows }, Head]>,
            &Coefficients<Cap, Head, Chips>,
            &Coefficients<Cap, Head, Chips>,
            usize,
        ),
    ) -> Self::Output {
        type Tile<Rows> = Symbol<<Rows as AxisFactor>::Axis>;
        type Tiles<Cap, Rows> = m![Cap / ({ Tile<Rows> })];
        const {
            assert!(
                Cap::SIZE.is_multiple_of(Rows::Axis::SIZE),
                "the tables hold whole tiles of rows"
            );
            assert!(
                Rows::Axis::SIZE.is_multiple_of(Rows::SIZE),
                "the slices hold equal parts of a tile's rows"
            );
        }
        let tile = index % const { Cap::SIZE / Rows::Axis::SIZE };
        let load = |device: &mut Device,
                    table: &Coefficients<Cap, Head, Chips>|
         -> DmTensor<bf16, Chips, C, S, m![{ Rows }, Head]> {
            let rows = contramap::<
                DmTensor<bf16, Chips, C, S, m![{ Rows }, OutputHalf, { Symbol<Row<Head>> }]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    Tiles<Cap, Rows>,
                    1,
                    m![{ Tiles<Cap, Rows> } = 1 # ({ Tiles<Cap, Rows> }), { Tile<Rows> }, OutputHalf, { Symbol<Row<Head>> }],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            Chips,
                            m![{ Tiles<Cap, Rows> }, { Tile<Rows> }, OutputHalf, { Symbol<Row<Head>> }],
                        >,
                        _,
                    >(table.view()),
                    tile,
                ),
            );
            view::relabel(rows)
        };
        let low = load(device, low);
        let high = load(device, high);
        mul(device, (input, &low, &high))
    }
}
