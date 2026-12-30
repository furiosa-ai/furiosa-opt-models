//! A norm's gain, written in the registers of the slices that scale by it.

use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::ve::Packets;
use crate::primitives::{Transport, contramap};

use super::super::{Chunk, Cluster, FeatureSlices};
use crate::tensor::Parameter;

/// A norm's learned per-feature scale, in a form the norm reads into each feature slice.
pub(crate) trait Learned<
    Width: AxisName,
    Chips: M,
    C: M = Cluster,
    S: M = FeatureSlices<Width>,
    Part: Count = Symbol<Chunk<Width>>,
>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]>;
}

/// A norm gain written in the feature slices of the rows it scales.
pub type InDm<Width, Chips = m![1]> =
    DmTensor<bf16, Chips, Cluster, FeatureSlices<Width>, m![Width % ({ Symbol<Chunk<Width>> })]>;

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        self.view().lanes(device)
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensorView<'_, bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            device,
            self.clone(),
        )
    }
}

/// The retained HBM gain, owned or borrowed, is written in the slices each time a norm reads it.
impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count, T> Learned<Width, Chips, C, S, Part>
    for Parameter<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        let in_dm = contramap::<
            DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]>,
            { Transport::Tdma },
            (),
            _,
        >(device, self.tensor());
        in_dm.lanes(device)
    }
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
