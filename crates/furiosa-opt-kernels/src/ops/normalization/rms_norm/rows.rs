//! Norms of rows in data memory: a row whole in its slice, or a `Part` of it in each.

use furiosa_opt_std::prelude::*;

use super::{
    RmsNorm,
    gain::{IntraGain, Learned},
    kernel::{SliceReduce, by_part, whole},
};
use crate::Module;
use crate::ops::method::{Direct, Main, Sub, Target};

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
        by_part::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _>(
            device,
            |device| &mut device.main,
            rows,
            &self.weight,
        )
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
    Gain: IntraGain<Width, X, C, S>,
> Module<&'a Wholes<X, C, S, Rows, Width>> for RmsNorm<Width, EPSILON, X, Gain>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(&self, device: &mut Device, rows: &'a Wholes<X, C, S, Rows, Width>) -> Self::Output {
        whole::<{ Tu::Main }, EPSILON, _, _, _, _, _>(
            device,
            |device| &mut device.main,
            rows,
            &self.weight,
        )
    }
}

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
    GC: M,
>
    Module<(
        &'a Parts<D, X, C, S, Rows, Width, Part>,
        &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
    )> for RmsNorm<Width, EPSILON, X, ()>
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain): (
            &'a Parts<D, X, C, S, Rows, Width, Part>,
            &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "RmsNorm gain cluster count must match input"
            );
        }
        // SAFETY: as many clusters, each holding the gain its own rows take.
        let gain = unsafe { gain.view().reshape::<X, C, S, m![Width % ({ Part })]>() };
        RmsNorm::<Width, EPSILON, X, _>::new(gain).forward(device, rows)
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
        RmsNorm::<Width, EPSILON, X, _>::new(gain).forward(device, rows)
    }
}

impl<
    'a,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    GC: M,
>
    Module<(
        &'a Parts<bf16, X, C, S, Rows, Width, Part>,
        &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
    )>
    for Target<
        RmsNorm<Width, EPSILON, X, ()>,
        Parts<bf16, X, C, S, Rows, Width, Part>,
        Direct<Main>,
    >
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'a Parts<bf16, X, C, S, Rows, Width, Part>,
            &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

impl<
    'a,
    Width: AxisName,
    const EPSILON: usize,
    X: M,
    C: M,
    S: SliceReduce<Width, Part>,
    Rows: M + 'static,
    Part: Count + 'static,
    GC: M,
>
    Module<(
        &'a Parts<bf16, X, C, S, Rows, Width, Part>,
        &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
    )>
    for Target<RmsNorm<Width, EPSILON, X, ()>, Parts<bf16, X, C, S, Rows, Width, Part>, Direct<Sub>>
{
    type Output = Parts<bf16, X, C, S, Rows, Width, Part>;

    fn forward(
        &self,
        device: &mut Device,
        (rows, gain): (
            &'a Parts<bf16, X, C, S, Rows, Width, Part>,
            &'a DmTensor<bf16, X, GC, S, m![Width % ({ Part })]>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                C::SIZE == GC::SIZE,
                "RmsNorm gain cluster count must match input"
            );
        }
        // SAFETY: as many clusters, each holding the gain its own rows take.
        let gain = unsafe { gain.view().reshape::<X, C, S, m![Width % ({ Part })]>() };
        by_part::<{ Tu::Sub }, EPSILON, _, _, _, _, _, _, _>(
            device,
            |device| &mut device.sub,
            rows,
            &gain,
        )
    }
}

impl<'a, Width: AxisName, const EPSILON: usize, X: M, C: M, S: M, Rows: M + 'static>
    Module<(
        &'a Wholes<X, C, S, Rows, Width>,
        &'a DmTensor<bf16, X, C, S, m![Width]>,
    )> for Target<RmsNorm<Width, EPSILON, X, ()>, Wholes<X, C, S, Rows, Width>, Direct<Main>>
{
    type Output = Wholes<X, C, S, Rows, Width>;

    fn forward(
        &self,
        device: &mut Device,
        args: (
            &'a Wholes<X, C, S, Rows, Width>,
            &'a DmTensor<bf16, X, C, S, m![Width]>,
        ),
    ) -> Self::Output {
        self.op.forward(device, args)
    }
}

impl<'a, Width: AxisName, const EPSILON: usize, X: M, C: M, S: M, Rows: M + 'static>
    Module<(
        &'a Wholes<X, C, S, Rows, Width>,
        &'a DmTensor<bf16, X, C, S, m![Width]>,
    )> for Target<RmsNorm<Width, EPSILON, X, ()>, Wholes<X, C, S, Rows, Width>, Direct<Sub>>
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
        whole::<{ Tu::Sub }, EPSILON, _, _, _, _, _>(device, |device| &mut device.sub, rows, gain)
    }
}
