//! Projections of a time embedding into the final norm's shift and scale of one timestep, and the
//! split of a conditioning payload into the shifts, scales and gates that modulate a block.

use crate::Module;
use crate::functional::activation::Silu;
use crate::functional::attention::packed::{Modality, Timestep};
use crate::functional::linear::kernel;
use crate::functional::normalization::Shift;
use crate::primitives::hardware::layout::Hbm;

use crate::primitives::{Transport, contramap};
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::marker::PhantomData;

axes![Chunks = 6, Part = 2];

/// A shift, then a scale, of each feature.
#[derive(Clone, Debug)]
pub struct ShiftScale<W>(PhantomData<W>);

impl<W: AxisName> AxisName for ShiftScale<W> {
    const NAME: Ident = Ident::new("ShiftScale");
    const SIZE: usize = 2 * W::SIZE;
}

/// The final norm's `(shift, scale)` of timestep `TIMESTEP` (video 0, audio 1): `bf16(silu(t))`
/// projected with an FP32 bias by `weight` and `bias`, rounded once, the shift features first.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HeadModulation<
    In: AxisName,
    W: AxisName,
    const TIMESTEP: usize,
    Chips: M = m![1],
    T = HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>,
    B = HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> (In, W, Chips)>,
}

impl<'x, In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T, B>
    Module<&'x HbmTensor<f32, Chips, m![Timestep, In]>>
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    type Output = Shift<W, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, Chips, m![Timestep, In]>,
    ) -> Self::Output {
        let activated = Silu.forward(&mut *device, time.view());
        let projected = kernel::add_bias::<Timestep, _, _, _, _, _, _>(
            device,
            (self.weight.borrow(), self.bias.borrow()),
            activated.view(),
        );
        let mut packed: HbmTensor<bf16, Chips, m![Timestep, { Symbol<ShiftScale<W>> }]> =
            HbmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), packed.view_mut()));
        let packed = Hbm::<Chips, m![Timestep, Part, W]>::regroup_view(packed.view());
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, Chips, m![W]> {
            let mut vector = HbmTensor::new();
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    packed
                        .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                        .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part),
                    Hbm::<Chips, m![Timestep = 1 # 2, Part = 1 # 2, W]>::regroup_view_mut(
                        vector.view_mut(),
                    ),
                ),
            );
            vector
        };
        (part(device, 0), part(device, 1))
    }
}

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}

/// Split attention shift/scale/gate followed by feed-forward shift/scale/gate.
#[derive(DeviceSend)]
pub struct SplitGates<Width>(pub PhantomData<Width>);

impl<Width> Default for SplitGates<Width> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// A conditioning payload packs a modulation's shift, then its scale.
pub struct ShiftFirst;

/// A conditioning payload packs a modulation's scale, then its shift.
pub struct ScaleFirst;

/// Split conditioning packed in `Order` into `(shift, scale)`.
#[derive(DeviceSend)]
pub struct SplitModulation<Width, Order = ShiftFirst>(pub PhantomData<(Width, Order)>);

impl<Width, Order> Default for SplitModulation<Width, Order> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// Split conditioning into normalization shift, scale and residual gate.
#[derive(DeviceSend)]
pub struct SplitGate<Width>(pub PhantomData<Width>);

impl<Width> Default for SplitGate<Width> {
    fn default() -> Self {
        Self(PhantomData)
    }
}
