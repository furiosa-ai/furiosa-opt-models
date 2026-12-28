//! Projections of a time embedding into the final norm's shift and scale of one timestep.

use crate::Module;
use crate::ops::functional::activation::Silu;
use crate::ops::functional::attention::packed::{Modality, Timestep};
use crate::ops::functional::linear::kernel;
use crate::ops::functional::normalization::Shift;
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
#[derive(DeviceSend)]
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
        let projected = kernel::Biased::<Timestep>(PhantomData).forward(
            &mut *device,
            ((self.weight.borrow(), self.bias.borrow()), activated.view()),
        );
        let mut packed: HbmTensor<bf16, Chips, m![Timestep, { Symbol<ShiftScale<W>> }]> =
            HbmTensor::new();
        projected
            .view()
            .to_hbm_view(&mut device.tdma, packed.view_mut());
        // SAFETY: a timestep's outputs are its shift, then its scale.
        let packed = unsafe { packed.view().reshape::<Chips, m![Timestep, Part, W]>() };
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, Chips, m![W]> {
            let mut vector = HbmTensor::new();
            packed
                .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part)
                .to_hbm_view(
                    &mut device.tdma,
                    // SAFETY: a part is its features in order.
                    unsafe {
                        vector
                            .view_mut()
                            .reshape::<Chips, m![Timestep = 1 # 2, Part = 1 # 2, W]>()
                    },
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
