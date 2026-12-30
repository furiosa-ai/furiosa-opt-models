//! Projections of a time embedding into the final norm's shift and scale of one timestep, and the
//! split of a conditioning payload into the shifts, scales and gates that modulate a block.

use crate::Module;
use crate::functional::activation::Silu;
use crate::functional::attention::packed::{Modality, Timestep};
use crate::functional::linear::kernel;
use crate::functional::normalization::Shift;
use crate::primitives::{Transport, contramap};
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
pub fn shift_scale<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M, T, B>(
    device: &mut Device,
    time: &HbmTensor<f32, Chips, m![Timestep, In]>,
    weight: &T,
    bias: &B,
) -> Shift<W, Chips>
where
    T: Borrow<HbmTensor<bf16, Chips, m![{ Symbol<ShiftScale<W>> }, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    let activated = Silu.forward(&mut *device, time.view());
    let projected = kernel::add_bias::<Timestep, _, _, _, _, _, _>(
        device,
        (weight.borrow(), bias.borrow()),
        activated.view(),
    );
    let mut packed: HbmTensor<bf16, Chips, m![Timestep, { Symbol<ShiftScale<W>> }]> =
        HbmTensor::new();
    contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), packed.view_mut()));
    let packed = packed.view().relabel::<Chips, m![Timestep, Part, W]>();
    let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, Chips, m![W]> {
        let mut vector = HbmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(
            device,
            (
                packed
                    .tile::<m![Timestep], 1, m![Timestep = 1 # 2, Part, W]>(TIMESTEP)
                    .tile::<m![Part], 1, m![Timestep = 1 # 2, Part = 1 # 2, W]>(part),
                vector.view_mut(),
            ),
        );
        vector
    };
    (part(device, 0), part(device, 1))
}

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}
