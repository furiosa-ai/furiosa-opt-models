//! A norm's gain, written in the registers of the slices that scale by it.

use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use crate::primitives::order::Packets;
use crate::primitives::{Transport, contramap};

use super::super::{Chunk, Cluster, FeatureSlices};
use super::SliceReduce;
use super::kernel::by_part;
use super::rows::Parts;
use crate::tensor::Parameter;

/// A norm's learned per-feature scale, in a form each feature slice reads its part of.
pub(crate) trait Learned<
    Width: AxisName,
    Chips: M,
    C: M = Cluster,
    S: M = FeatureSlices<Width>,
    Part: Count = Symbol<Chunk<Width>>,
>
{
    /// Each of `rows` over its root mean square, times this scale.
    fn normalize<const EPSILON: usize, D, Rows>(
        &self,
        device: &mut Device,
        rows: &Parts<D, Chips, C, S, Rows, Width, Part>,
    ) -> Parts<bf16, Chips, C, S, Rows, Width, Part>
    where
        D: MaterializableScalar + FetchCast<f32>,
        S: SliceReduce<Width, Part>,
        Rows: M + 'static,
        Part: 'static;
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn normalize<const EPSILON: usize, D, Rows>(
        &self,
        device: &mut Device,
        rows: &Parts<D, Chips, C, S, Rows, Width, Part>,
    ) -> Parts<bf16, Chips, C, S, Rows, Width, Part>
    where
        D: MaterializableScalar + FetchCast<f32>,
        S: SliceReduce<Width, Part>,
        Rows: M + 'static,
        Part: 'static,
    {
        by_part::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _>(device, rows, |device| {
            part_lanes(device, self.view())
        })
    }
}

/// The retained HBM gain, owned or borrowed, is written in the slices each time a norm reads it.
impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count, T> Learned<Width, Chips, C, S, Part>
    for Parameter<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn normalize<const EPSILON: usize, D, Rows>(
        &self,
        device: &mut Device,
        rows: &Parts<D, Chips, C, S, Rows, Width, Part>,
    ) -> Parts<bf16, Chips, C, S, Rows, Width, Part>
    where
        D: MaterializableScalar + FetchCast<f32>,
        S: SliceReduce<Width, Part>,
        Rows: M + 'static,
        Part: 'static,
    {
        by_part::<{ Tu::Main }, EPSILON, _, _, _, _, _, _, _>(device, rows, |device| {
            let gain = contramap::<
                DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>,
                { Transport::Tdma },
                (),
                _,
            >(&mut *device, self.tensor());
            part_lanes(device, gain.view())
        })
    }
}

/// Each slice's part of a gain, in the registers of a norm of rows held in the same parts.
pub(super) fn part_lanes<Width: AxisName, Chips: M, C: M, S: M, Part: Count>(
    device: &mut Device,
    gain: DmTensorView<'_, bf16, Chips, C, S, m![Width % ({ Part })]>,
) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(device, gain)
}

/// A gain held whole in each slice, in the registers of an intra-slice norm.
pub(super) fn whole_lanes<Width: AxisName, Chips: M, C: M, S: M>(
    device: &mut Device,
    gain: &DmTensor<bf16, Chips, C, S, m![Width]>,
) -> VrfTensor<f32, Chips, C, S, m![Width]> {
    type Eights<Width> =
        Packets<m![Width / 8], m![Width % 8], m![Width % 8], m![Width / 16], m![Width % 16]>;
    contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, Eights<Width>, _>(
        device,
        gain.view(),
    )
}
