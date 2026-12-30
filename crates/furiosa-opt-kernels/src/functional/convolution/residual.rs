//! Elementwise sums of time-major frames: residual updates and the average of parallel blocks.

use furiosa_opt_std::prelude::*;

use super::frames::{self, Blocked, Frames, LEAD, Pads, Row, Window};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{ZipWith, zip_with};

axes![Term = 2];

/// `(x + y) * scale` on every row of each block.
pub(crate) fn sum_blocks<C: AxisName, S: Window, X: M>(
    device: &mut Device,
    x: &Blocked<f32, C, S, X>,
    y: &Blocked<f32, C, S, X>,
    scale: f32,
) -> Blocked<f32, C, S, X> {
    zip_with(
        device,
        ZipWith::<Blocked<f32, C, S, X>, Interleave<m![{ Row<S> }, C / 8]>>::eights(|pair, ()| {
            pair.narrow().zip_add().mul(scale).widen()
        }),
        (x.view(), y.view(), ()),
    )
}

/// The sum of two frames, in the slices of their row blocks.
pub(crate) fn sum<C: AxisName, S: Window, X: M>(
    device: &mut Device,
    x: &Frames<f32, C, S, X>,
    y: &Frames<f32, C, S, X>,
) -> Blocked<f32, C, S, X> {
    let x = frames::rows::<_, _, S, _>(&mut *device, x, LEAD);
    let y = frames::rows::<_, _, S, _>(&mut *device, y, LEAD);
    sum_blocks(device, &x, &y, 1.0)
}

/// The mean of three branches, its pads filled as `P` does.
pub(crate) fn mean<C: AxisName, S: Window, P: Pads, X: M>(
    device: &mut Device,
    (a, (b, c)): &(
        Frames<f32, C, S, X>,
        (Frames<f32, C, S, X>, Frames<f32, C, S, X>),
    ),
) -> Frames<f32, C, S, X> {
    let rows = {
        let partial = sum(&mut *device, a, b);
        let c = frames::rows::<_, _, S, _>(&mut *device, c, LEAD);
        sum_blocks(&mut *device, &partial, &c, 1.0 / 3.0)
    };
    let mut output = Frames::<f32, C, S, X>::new();
    frames::store::<_, _, S, _>(&mut *device, &rows, &mut output);
    P::fill(device, &mut output, S::SAMPLES);
    output
}
