//! Running sums kept in place, one tile of the leading element axis at a time.

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::ve::Packets;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};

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
pub fn accumulate_tile<Chips: M, C: M, S: M, Cap: AxisName, I: M>(
    device: &mut Device,
    sum: &mut Tiled<Chips, C, S, Cap, I>,
    at: usize,
    x: &Tiled<Chips, C, S, Cap, I>,
) {
    let before = held(device, sum, at);
    map(
        device,
        Map::<DmTensor<bf16, Chips, C, S, Place<Cap, I>>, Eights<I>>::on(|x| x.plus(&before)),
        (
            x.view().tile::<m![Cap], 1, At<Cap, I>>(at),
            sum.view_mut().tile::<m![Cap], 1, Place<Cap, I>>(at),
        ),
    );
}

/// Adds the same tile of one tensor, or of two, to tile `.1` of a running sum.
///
/// The terms are summed in FP32 and rounded once.
pub fn accumulate_sum<Chips: M, C: M, S: M, Cap: AxisName, I: M>(
    device: &mut Device,
    sum: &mut Tiled<Chips, C, S, Cap, I>,
    at: usize,
    (x, y): (&Tiled<Chips, C, S, Cap, I>, &Tiled<Chips, C, S, Cap, I>),
) {
    let before = held(device, sum, at);
    zip_with(
        device,
        ZipWith::<DmTensor<bf16, Chips, C, S, Place<Cap, I>>, Interleave<m![{ I } / 8]>>::eights(
            |pair, before| pair.narrow().zip_add().widen().plus(before),
        ),
        (
            x.view().tile::<m![Cap], 1, At<Cap, I>>(at),
            y.view().tile::<m![Cap], 1, At<Cap, I>>(at),
            &before,
            sum.view_mut().tile::<m![Cap], 1, Place<Cap, I>>(at),
        ),
    );
}

/// Tile `at` of the sum, in FP32.
fn held<Chips: M, C: M, S: M, Cap: AxisName, I: M>(
    device: &mut Device,
    sum: &Tiled<Chips, C, S, Cap, I>,
    at: usize,
) -> VrfTensor<f32, Chips, C, S, I> {
    contramap::<VrfTensor<f32, Chips, C, S, I>, { Transport::Direct(Tu::Sub) }, Eights<I>, _>(
        device,
        sum.view().tile::<m![Cap], 1, At<Cap, I>>(at),
    )
}
