//! Heads rotated where they lie in data memory.

use super::{OutputHalf, Rotary, Row};
use crate::Module;
use crate::functional::elementwise::{complex::Coefficients, mul};
use crate::primitives::{Transport, contramap};
use crate::tensor::{layout::AxisFactor, prelude::*, view};

/// Rows of whole heads turned by row tile `index` of the coefficient tables, modulo the tiles they
/// hold.
impl<Head: AxisName, P: M, C: M, S: Cells, R: AxisFactor + Cells, Cap: AxisName>
    Module<(
        &DmTensor<bf16, P, C, S, m![{ R }, Head]>,
        &Coefficients<Cap, Head, P>,
        &Coefficients<Cap, Head, P>,
        usize,
    )> for Rotary<Head, Head, bf16, P>
{
    type Output = DmTensor<bf16, P, C, S, m![{ R }, Head]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, low, high, index): (
            &DmTensor<bf16, P, C, S, m![{ R }, Head]>,
            &Coefficients<Cap, Head, P>,
            &Coefficients<Cap, Head, P>,
            usize,
        ),
    ) -> Self::Output {
        type Tile<R> = Symbol<<R as AxisFactor>::Axis>;
        type Tiles<Cap, R> = m![Cap / ({ Tile<R> })];
        const {
            assert!(
                Cap::SIZE.is_multiple_of(R::Axis::SIZE),
                "the tables hold whole tiles of rows"
            );
            assert!(
                R::Axis::SIZE.is_multiple_of(R::SIZE),
                "the slices hold equal parts of a tile's rows"
            );
        }
        let tile = index % const { Cap::SIZE / R::Axis::SIZE };
        let load = |device: &mut Device,
                    table: &Coefficients<Cap, Head, P>|
         -> DmTensor<bf16, P, C, S, m![{ R }, Head]> {
            let rows = contramap::<
                DmTensor<bf16, P, C, S, m![{ R }, OutputHalf, { Symbol<Row<Head>> }]>,
                { Transport::Tdma },
                (),
                _,
            >(
                device,
                view::tile::<
                    Tiles<Cap, R>,
                    1,
                    m![{ Tiles<Cap, R> } = 1 # ({ Tiles<Cap, R> }), { Tile<R> }, OutputHalf, { Symbol<Row<Head>> }],
                    _,
                >(
                    view::relabel::<
                        HbmTensorView<
                            _,
                            P,
                            m![{ Tiles<Cap, R> }, { Tile<R> }, OutputHalf, { Symbol<Row<Head>> }],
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
