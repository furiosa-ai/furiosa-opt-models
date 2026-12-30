//! Norms of rows in data memory: a row whole in its slice, or a `Part` of it in each.

use super::SliceReduce;
use super::gain::part_lanes;
use super::kernel::{by_part, rms_norm_rows};
use furiosa_opt_std::prelude::*;

/// `Rows` rows, a `Part` of each in a slice, and `Rows` rows whole.
pub(crate) type Parts<D, X, C, S, Rows, Width, Part> =
    DmTensor<D, X, C, S, m![{ Rows }, Width % ({ Part })]>;
pub(crate) type Wholes<X, C, S, Rows, Width> = DmTensor<bf16, X, C, S, m![{ Rows }, Width]>;

/// Each row over its root mean square, times `gain`, on `UNIT`: a `Part` of every row lies in each
/// slice, with that part of the gain in as many clusters.
pub(crate) fn rms_norm_parts<
    const UNIT: Tu,
    const EPSILON: usize,
    D,
    Width,
    X,
    C,
    S,
    Rows,
    Part,
    GC,
>(
    device: &mut Device,
    rows: &Parts<D, X, C, S, Rows, Width, Part>,
    gain: &DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
) -> Parts<bf16, X, C, S, Rows, Width, Part>
where
    Device: AsMut<TuContext<UNIT>>,
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    GC: M,
{
    const {
        assert!(
            C::SIZE == GC::SIZE,
            "a norm's gain lies in as many clusters as its rows"
        );
    }
    // SAFETY: as many clusters, each holding the gain its own rows take.
    let gain = unsafe { gain.view().reshape::<X, C, S, m![Width % ({ Part })]>() };
    by_part::<UNIT, EPSILON, _, _, _, _, _, _, _>(device, rows, |device| part_lanes(device, gain))
}

/// [`norm_parts`] of rows that each lie whole in a slice, beside the whole gain.
pub(crate) fn rms_norm<const UNIT: Tu, const EPSILON: usize, Width, X, C, S, Rows>(
    device: &mut Device,
    rows: &Wholes<X, C, S, Rows, Width>,
    gain: &DmTensor<bf16, X, C, S, m![Width]>,
) -> Wholes<X, C, S, Rows, Width>
where
    Device: AsMut<TuContext<UNIT>>,
    Width: AxisName,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
{
    rms_norm_rows::<UNIT, EPSILON, _, _, _, _, _>(device, rows, gain)
}
