//! An RMS norm's rows in tiles its vector registers hold: whole tiles, then a last one that may
//! be partial, each normalized from its rows' variances and the gain.

use crate::Module;
use crate::ops::functional::normalization::Lanes;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{Map, Packets, Prefix};
use crate::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

/// `T` rows of `E` features each, eight at a time.
pub(crate) type Eights<T, E> = Packets<m![{ T }, { E } / 8], m![{ E } % 8]>;

/// `LEN` rows of `T`, to read and to write.
pub(crate) type Window<T, const LEN: usize> = m![{ T } = { LEN } # ({ T } / 1)];
pub(crate) type Place<T, const LEN: usize> = m![{ T } = { LEN } #{!} ({ T } / 1)];

/// The same rows as the raw passes of [`vector::norm`](crate::ops::functional::linear::vector::norm) take
/// them.
pub(crate) type Rows<T, E> =
    Lanes<m![{ T }, { E } / 8], m![{ E } % 8], m![{ T }, { E } / 4], m![{ E } % 4]>;

/// A norm's rows, their variances and the gain.
pub(crate) type Inputs<'a, C, P, T, E> = (
    &'a DmTensor<bf16, Chip, C, P, m![{ T }, { E }]>,
    &'a DmTensor<f32, Chip, C, P, m![{ T }, 1 # 8]>,
    &'a VrfTensor<f32, Chip, C, P, E>,
);

/// Normalizes the `LEN` rows of `T` from row `start` into the same rows of `output`, of which
/// `live` are written.
pub(crate) fn normalize<const LEN: usize, C: M, P: M, T: M, E: M>(
    context: &mut Device,
    (rows, variance, gain): Inputs<'_, C, P, T, E>,
    output: &mut DmTensor<bf16, Chip, C, P, m![{ T }, { E }]>,
    start: usize,
    live: usize,
) {
    type Register<C, P, T, const LEN: usize> =
        VrfTensor<f32, Chip, C, P, m![{ T } = { LEN }, 1 # 8]>;
    type Square<T, const LEN: usize> =
        Packets<Window<T, LEN>, m![1 # 8], m![1 # 8], Window<T, LEN>, m![1 # 2]>;
    let inverse = Map::<Register<C, P, T, LEN>, Square<T, LEN>>::on(Main, |square| {
        square.first().rsqrt().pad()
    })
    .forward(
        &mut *context,
        variance
            .view()
            .tile::<T, LEN, m![{ Window<T, LEN> }, 1 # 8]>(start),
    );
    Map::<DmTensor<bf16, Chip, C, P, m![{ Place<T, LEN> }, { E }]>, Eights<Window<T, LEN>, E>>::on(
        Main,
        |x| x.narrow().mul(&inverse).mul1(gain).widen(),
    )
    .forward(
        context,
        (
            rows.view()
                .tile::<T, LEN, m![{ Window<T, LEN> }, { E }]>(start),
            output
                .view_mut()
                .tile::<T, LEN, m![{ Place<T, LEN> }, { E }]>(start),
            Prefix::<m![{ T } = { LEN }]>::new(live),
        ),
    );
}
