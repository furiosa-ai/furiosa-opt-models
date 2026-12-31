//! Norms of each attention head alone: its gain and epsilon over head rows in HBM or on chip.

use crate::Module;
use crate::functional::attention::Rows;
pub use crate::functional::attention::full::head::Replicated;
use crate::functional::attention::full::heads::tiles::Major;
use crate::functional::normalization::{self, rms_norm};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// Each head normalized alone over flattened feature columns, its `weight` gain in the order the
/// `Rotated` rotation pairs the features; `EPSILON` holds epsilon's FP32 bits, which a load places.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HeadNorm<
    Head: AxisName,
    Chips: M = m![1],
    Parameter = HbmTensor<f32, Chips, m![Head]>,
    Epsilon = HbmTensor<f32, Chips, m![1]>,
    const EPSILON: usize = { normalization::EPSILON },
    Rotated = Head,
> {
    pub weight: Parameter,
    pub epsilon: Epsilon,
    pub head: PhantomData<(Head, Chips, Rotated)>,
}

impl<Head: AxisName, Width: AxisName, Count: AxisName> Module<&Rows<f32, Count, Width>>
    for HeadNorm<Head>
{
    type Output = Rows<f32, Count, Width>;

    fn forward(&self, _: &mut Device, _: &Rows<f32, Count, Width>) -> Self::Output {
        const { assert!(Head::SIZE > 0 && Width::SIZE % Head::SIZE == 0) };
        todo!("NPU per-head RMS normalization with shared head-width weight and FP32 statistics")
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<&HbmTensor<bf16, Chips, m![Count, Width]>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Count, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Count, Width]>,
    ) -> Self::Output {
        rms_norm(device, (input, self.weight.borrow(), self.epsilon.borrow()))
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = Live<HbmTensor<bf16, Chips, m![Count, Width]>, Count>;

    fn forward(
        &self,
        device: &mut Device,
        input: Live<&HbmTensor<bf16, Chips, m![Count, Width]>, Count>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        rms_norm(
            device,
            (
                input.with(*input.value()),
                &mut output,
                self.weight.borrow(),
                self.epsilon.borrow(),
            ),
        );
        input.with(output)
    }
}

impl<
    Head: AxisName,
    Width: AxisName,
    Count: AxisName,
    Chips: M,
    Parameter,
    Epsilon,
    const EPSILON: usize,
    Rotated,
> crate::Module<&Major<Count, Width, Head, Chips>>
    for HeadNorm<Head, Chips, Parameter, Epsilon, EPSILON, Rotated>
where
    Parameter: Borrow<HbmTensor<f32, Chips, m![Head]>>,
    Epsilon: Borrow<HbmTensor<f32, Chips, m![1]>>,
{
    type Output = Major<Count, Width, Head, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &Major<Count, Width, Head, Chips>,
    ) -> Self::Output {
        rms_norm(device, (input, self.weight.borrow(), self.epsilon.borrow()))
    }
}
