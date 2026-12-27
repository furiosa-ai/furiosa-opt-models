//! Running sums kept in place, one tile of the leading element axis at a time.

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::method::{Main, Sub};
use crate::ops::primitives::{Contramap, Interleave, Map, Ordered, Packets, ZipWith};

type Tiled<Chips, C, S, Cap, I> = DmTensor<bf16, Chips, C, S, Pair<Symbol<Cap>, I>>;

/// One tile, to read and to write.
type At<Cap, I> = m![Cap = 1 # Cap, { I }];
type Place<Cap, I> = m![Cap = 1 #{!} Cap, { I }];

/// A tile in packets of eight, fetched by sixteen.
type Eights<I> =
    Packets<m![{ I } / 8], m![{ I } % 8], m![{ I } % 8], m![{ I } / 16], m![{ I } % 16]>;

/// Adds the same tile of one tensor, or of two, to tile `.1` of a running sum.
///
/// The terms are summed in FP32 and rounded once.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct AccumulateTile;

impl<Chips: M, C: M, S: M, Cap: AxisName, I: M>
    Module<(
        &mut Tiled<Chips, C, S, Cap, I>,
        usize,
        &Tiled<Chips, C, S, Cap, I>,
    )> for AccumulateTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (sum, at, x): (
            &mut Tiled<Chips, C, S, Cap, I>,
            usize,
            &Tiled<Chips, C, S, Cap, I>,
        ),
    ) -> Self::Output {
        let before = held(device, sum, at);
        let order = Map::<DmTensor<bf16, Chips, C, S, Place<Cap, I>>, Eights<I>>::on(Main, |x| {
            x.plus(&before)
        });
        order.forward(
            device,
            (
                x.view().tile::<m![Cap], 1, At<Cap, I>>(at),
                sum.view_mut().tile::<m![Cap], 1, Place<Cap, I>>(at),
            ),
        );
    }
}

impl<Chips: M, C: M, S: M, Cap: AxisName, I: M>
    Module<(
        &mut Tiled<Chips, C, S, Cap, I>,
        usize,
        (&Tiled<Chips, C, S, Cap, I>, &Tiled<Chips, C, S, Cap, I>),
    )> for AccumulateTile
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (sum, at, (x, y)): (
            &mut Tiled<Chips, C, S, Cap, I>,
            usize,
            (&Tiled<Chips, C, S, Cap, I>, &Tiled<Chips, C, S, Cap, I>),
        ),
    ) -> Self::Output {
        let before = held(device, sum, at);
        ZipWith::<DmTensor<bf16, Chips, C, S, Place<Cap, I>>, Interleave<m![{ I } / 8]>>::eights(
            Main,
            |pair, before| pair.narrow().zip_add().widen().plus(before),
        )
        .forward(
            device,
            (
                x.view().tile::<m![Cap], 1, At<Cap, I>>(at),
                y.view().tile::<m![Cap], 1, At<Cap, I>>(at),
                &before,
                sum.view_mut().tile::<m![Cap], 1, Place<Cap, I>>(at),
            ),
        );
    }
}

/// Tile `at` of the sum, in FP32.
fn held<Chips: M, C: M, S: M, Cap: AxisName, I: M>(
    device: &mut Device,
    sum: &Tiled<Chips, C, S, Cap, I>,
    at: usize,
) -> VrfTensor<f32, Chips, C, S, I> {
    Contramap::<VrfTensor<f32, Chips, C, S, I>, Ordered<Eights<I>, Sub>>::new()
        .forward(device, sum.view().tile::<m![Cap], 1, At<Cap, I>>(at))
}
