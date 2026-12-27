//! A norm's gain, written in the registers of the slices that scale by it.

use core::borrow::Borrow;

use furiosa_opt_std::prelude::*;

use super::super::{Chunk, Cluster, FeatureSlices};
use crate::tensor::form::Weight;

/// A norm's learned per-feature scale, in a form the norm reads into each feature slice.
pub trait Learned<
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
        device
            .sub
            .begin(self.view())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count> Learned<Width, Chips, C, S, Part>
    for DmTensorView<'_, bf16, Chips, C, S, m![Width % ({ Part })]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        device
            .sub
            .begin(self.clone())
            .fetch::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![Width % ({ Part }) / 8], m![Width % 8]>()
            .to_vrf()
    }
}

/// The retained HBM gain, owned or borrowed, is written in the slices each time a norm reads it.
impl<Width: AxisName, Chips: M, C: M, S: M, Part: Count, T> Learned<Width, Chips, C, S, Part>
    for Weight<m![Width], Chips, T>
where
    T: Borrow<HbmTensor<bf16, Chips, m![Width]>>,
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width % ({ Part })]> {
        let in_dm: DmTensor<bf16, Chips, C, S, m![Width % ({ Part })]> =
            self.tensor().to_dm(&mut device.tdma);
        in_dm.lanes(device)
    }
}

/// A full-width per-feature scale read into VRF for an intra-slice norm.
pub trait IntraGain<Width: AxisName, Chips: M, C: M, S: M> {
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]>;
}

impl<Width: AxisName, Chips: M, C: M, S: M> IntraGain<Width, Chips, C, S>
    for DmTensor<bf16, Chips, C, S, m![Width]>
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        device
            .sub
            .begin(self.view())
            .fetch::<m![Width / 16], m![Width % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![Width / 8], m![Width % 8]>()
            .to_vrf()
    }
}

impl<Width: AxisName, Chips: M, C: M, S: M, G: IntraGain<Width, Chips, C, S>>
    IntraGain<Width, Chips, C, S> for &G
{
    fn lanes(&self, device: &mut Device) -> VrfTensor<f32, Chips, C, S, m![Width]> {
        (*self).lanes(device)
    }
}
