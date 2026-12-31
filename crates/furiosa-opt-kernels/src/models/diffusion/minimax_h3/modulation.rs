//! The shift and scale that a final head's norm takes from the time, and the axes a modulation
//! projects to.

use crate::Module;
use crate::functional::activation::silu;
use crate::functional::linear::kernel::Result as Projected;
use crate::functional::linear::linear;
use crate::functional::normalization::Shift;
use crate::functional::shape::packed::{Modality, Timestep};
use crate::modules::linear::Linear;
use crate::primitives::{Transport, contramap};
use crate::tensor::live::Live;
use crate::tensor::memory::{Memory, Transfer};
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// One timestep's final shift and scale: FP32 SiLU, BF16 rounding, then a projection with an FP32
/// bias rounded once, the shift features first.
///
/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py>
#[derive(DeviceSend, Transfer)]
pub struct Modulation<const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory> {
    #[transfer(flatten)]
    pub linear: Linear<
        X::Tensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>,
        X::Tensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>,
    >,
}

impl<'x, const TIMESTEP: usize, In: AxisName, W: AxisName, C: M + 'static, X: Memory>
    Module<&'x HbmTensor<f32, C, m![Timestep, In]>> for Modulation<TIMESTEP, In, W, C, X>
where
    X::Tensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>:
        Borrow<HbmTensor<bf16, C, m![{ Symbol<ShiftScale<W>> }, In]>>,
    X::Tensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>:
        Borrow<HbmTensor<f32, C, m![{ Symbol<ShiftScale<W>> }, 1 # 8]>>,
{
    type Output = Shift<W, C>;

    fn forward(
        &self,
        device: &mut Device,
        time: &'x HbmTensor<f32, C, m![Timestep, In]>,
    ) -> Self::Output {
        let activated = silu(&mut *device, time.view());
        let activated = Live::<(), Timestep>::all().with(activated.view());
        let Linear { weight, bias } = &self.linear;
        let projected: Projected<In, ShiftScale<W>, Timestep, C> =
            linear(&mut *device, (activated, weight.borrow(), bias.borrow()));
        let mut packed: HbmTensor<bf16, C, m![Timestep, { Symbol<ShiftScale<W>> }]> =
            HbmTensor::new();
        contramap::<_, { Transport::Tdma }, (), _>(device, (projected.view(), packed.view_mut()));
        let packed = packed.view().relabel::<C, m![Timestep, Part, W]>();
        let part = |device: &mut Device, part: usize| -> HbmTensor<bf16, C, m![W]> {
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

axes![Chunks = 6, Part = 2];
