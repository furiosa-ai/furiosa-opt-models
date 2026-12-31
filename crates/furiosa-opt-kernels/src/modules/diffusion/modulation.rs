//! A gated residual whose norm the condition modulates, which each modulated block is built from,
//! and the norm and the splits of the condition it reads.

use crate::Module;
use crate::functional::activation::silu;
use crate::functional::linear::kernel::Result as Projected;
use crate::functional::linear::linear;
use crate::functional::normalization::Shift;
use crate::functional::shape::packed::{Modality, Timestep};
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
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

/// Six modulation chunks of each modality: one projection output per timestep.
#[derive(Clone, Debug)]
pub struct Modulations<W>(PhantomData<W>);

impl<W: AxisName> AxisName for Modulations<W> {
    const NAME: Ident = Ident::new("Modulations");
    const SIZE: usize = Modality::SIZE * Chunks::SIZE * W::SIZE;
}

/// Apply affine-free layer norm, then multiply by `1 + scale` and add shift.
#[derive(DeviceSend)]
pub struct AdaptiveNorm {
    /// Stabilizer added to the normalization variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
}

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
        let activated = silu(&mut *device, time.view());
        let activated = Live::<(), Timestep>::all().with(activated.view());
        let projected: Projected<In, ShiftScale<W>, Timestep, Chips> = linear(
            &mut *device,
            (activated, self.weight.borrow(), self.bias.borrow()),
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
}
