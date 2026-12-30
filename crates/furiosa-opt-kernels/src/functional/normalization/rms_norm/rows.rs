//! Norms of rows in data memory: a row whole in its slice, or a `Part` of it in each.

use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use super::{
    RmsNorm, SliceReduce,
    gain::Learned,
    kernel::{by_part, whole},
};
use crate::Module;

/// `Rows` rows, a `Part` of each in a slice, and `Rows` rows whole.
type Parts<D, X, C, S, Rows, Width, Part> = DmTensor<D, X, C, S, m![{ Rows }, Width % ({ Part })]>;
type Wholes<X, C, S, Rows, Width> = DmTensor<bf16, X, C, S, m![{ Rows }, Width]>;

impl<
    'a,
    D: MaterializableScalar + FetchCast<f32>,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    Gain: Learned<Width, X, C, S, Part>,
> Module<&'a Parts<D, X, C, S, Rows, Width, Part>> for RmsNorm<Width, EPSILON, X, Gain>
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        rows: &'a Parts<D, X, C, S, Rows, Width, Part>,
    ) -> Self::Output {
        by_part::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _>(device, rows, &self.weight)
    }
}

impl<
    'a,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: M,
    Rows: M + 'static,
    Gain: Borrow<DmTensor<bf16, X, C, S, m![Width]>>,
> Module<&'a Wholes<X, C, S, Rows, Width>> for RmsNorm<Width, EPSILON, X, Gain>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(&self, device: &mut Device, rows: &'a Wholes<X, C, S, Rows, Width>) -> Self::Output {
        whole::<{ Tu::Main }, EPSILON, _, _, _, _, _>(device, rows, self.weight.borrow())
    }
}

impl<'a, Width: AxisName, const EPSILON: usize, X: M, C: M, S: M, Rows: M + 'static>
    Module<(
        &'a Wholes<X, C, S, Rows, Width>,
        &'a DmTensor<bf16, X, C, S, m![Width]>,
    )> for RmsNorm<Width, EPSILON, X, ()>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain): (
            &'a Wholes<X, C, S, Rows, Width>,
            &'a DmTensor<bf16, X, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        norm_rows::<{ Tu::Main }, EPSILON, _, _, _, _, _>(device, rows, gain)
    }
}

/// Each row over its root mean square, times `gain`, on `UNIT`: a `Part` of every row lies in each
/// slice, with that part of the gain in as many clusters.
pub(crate) fn norm_parts<const UNIT: Tu, const EPSILON: usize, D, Width, X, C, S, Rows, Part, GC>(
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
    by_part::<UNIT, EPSILON, _, _, _, _, _, _, _>(device, rows, &gain)
}

/// [`norm_parts`] of rows that each lie whole in a slice, beside the whole gain.
pub(crate) fn norm_rows<const UNIT: Tu, const EPSILON: usize, Width, X, C, S, Rows>(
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
    whole::<UNIT, EPSILON, _, _, _, _, _>(device, rows, gain)
}
