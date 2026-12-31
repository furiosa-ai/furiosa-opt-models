//! Bidirectional attention of tiles whose keys fit one span.

use crate::Module;
use crate::functional::attention::flash::Duo;
use crate::functional::attention::scaled_dot_product_attention;
use crate::functional::attention::single::{
    Head, Major, Quad, Rotation, Rows, Tokens, TokensView, Trips, Visible,
};
use crate::functional::rotary::rotate;
use crate::modules::attention::dot_product::DotProduct;
use crate::tensor::{prelude::*, scalar::F32, view};
use core::marker::PhantomData;

impl<Trips: AxisName, Heads: AxisName, Chips: M, const SCALE: usize>
    Module<(
        (
            TokensView<'_, Trips, Chips>,
            TokensView<'_, Trips, Chips>,
            TokensView<'_, Trips, Chips>,
        ),
        &Visible<Chips>,
    )> for DotProduct<PhantomData<Heads>, F32<SCALE>>
{
    type Output = Tokens<Trips, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, visible): (
            (
                TokensView<'_, Trips, Chips>,
                TokensView<'_, Trips, Chips>,
                TokensView<'_, Trips, Chips>,
            ),
            &Visible<Chips>,
        ),
    ) -> Self::Output {
        scaled_dot_product_attention(device, (rows, visible, self.scale))
    }
}

/// Bidirectional attention of a head-major 2,048-row tile over its visible keys, eight heads a
/// trip, each row rotated by its own rotation; an absent key's row gets an output no row reads.
impl<W: AxisName, Heads: AxisName, Chips: M, const BITS: usize>
    Module<(
        &Major<W, Chips>,
        &Major<W, Chips>,
        &Major<W, Chips>,
        (&Rotation<Chips>, &Visible<Chips>),
    )> for DotProduct<PhantomData<Heads>, F32<BITS>>
{
    type Output = Major<W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (rotation, visible)): (
            &Major<W, Chips>,
            &Major<W, Chips>,
            &Major<W, Chips>,
            (&Rotation<Chips>, &Visible<Chips>),
        ),
    ) -> Self::Output {
        const {
            assert!(
                Heads::SIZE == 8 * Trips::<W>::SIZE,
                "a chip attends its heads eight a trip"
            )
        };
        let query = rotate(&mut *device, (query, rotation));
        let key = rotate(&mut *device, (key, rotation));
        let output = self.forward(
            device,
            (
                (
                    view::relabel::<
                        HbmTensorView<_, Chips, m![{ Symbol<Trips<W>> }, Duo, Quad, Rows, Head]>,
                        _,
                    >(query.view()),
                    view::relabel::<
                        HbmTensorView<_, Chips, m![{ Symbol<Trips<W>> }, Duo, Quad, Rows, Head]>,
                        _,
                    >(key.view()),
                    view::relabel::<
                        HbmTensorView<_, Chips, m![{ Symbol<Trips<W>> }, Duo, Quad, Rows, Head]>,
                        _,
                    >(value.view()),
                ),
                visible,
            ),
        );
        view::relabel(output)
    }
}

/// Bidirectional attention of a head-major tile, its operands lent as a layer's context.
impl<'c, 'o, W: AxisName, Heads: AxisName, Chips: M, const BITS: usize>
    Module<(
        &Major<W, Chips>,
        &Major<W, Chips>,
        &Major<W, Chips>,
        &'c mut (&'o Rotation<Chips>, &'o Visible<Chips>),
    )> for DotProduct<PhantomData<Heads>, F32<BITS>>
{
    type Output = Major<W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, context): (
            &Major<W, Chips>,
            &Major<W, Chips>,
            &Major<W, Chips>,
            &'c mut (&'o Rotation<Chips>, &'o Visible<Chips>),
        ),
    ) -> Self::Output {
        let (rotation, visible) = *context;
        self.forward(device, (query, key, value, (rotation, visible)))
    }
}
