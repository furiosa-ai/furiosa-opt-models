//! A projection by a BF16 weight whose FP32 bias is added before the one rounding, or after none.

use super::Affine;
use crate::Module;
use crate::functional::linear::rows;
use crate::tensor::memory::Transfer;
use core::borrow::Borrow;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// BF16 coefficients with an FP32 bias whose FP32 sums come out unrounded: its checkpoint's
/// `weight` and `bias`, held as `W` and `B`, the HBM tensors or borrows of them.
#[derive(DeviceSend)]
pub struct Unrounded<
    In: AxisName,
    Out: AxisName,
    Chips: M = m![1],
    W = HbmTensor<bf16, Chips, m![Out, In]>,
    B = HbmTensor<f32, Chips, m![Out]>,
>(pub Affine<W, B>, pub PhantomData<fn() -> (In, Out, Chips)>);

/// Rows in HBM project block by block into FP32 rows in HBM, each output's bias added to its sum.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M, W, B>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for Unrounded<In, Out, Chips, W, B>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<f32, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<f32, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        let (weight, bias): (
            &HbmTensor<bf16, Chips, m![Out, In]>,
            &HbmTensor<f32, Chips, m![Out]>,
        ) = (self.0.weight.borrow(), self.0.bias.borrow());
        rows::project(device, (weight, bias), input, &mut output);
        output
    }
}

/// A biased projection whose output rows come out head-major, each head's `H` features in order,
/// from its checkpoint's `weight` and `bias` held as `W` and `B`, owned or borrowed.
#[derive(DeviceSend, Transfer)]
pub struct PerHead<
    In: AxisName,
    Out: AxisName,
    H: AxisName,
    Chips: M = m![1],
    W = HbmTensor<bf16, Chips, m![Out, In]>,
    B = HbmTensor<f32, Chips, m![Out]>,
>(
    pub Affine<W, B>,
    pub PhantomData<fn() -> (In, Out, H, Chips)>,
);

/// Rows in HBM project block by block into head-major rows in HBM.
impl<'x, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M, W, B>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for PerHead<In, Out, H, Chips, W, B>
where
    W: Borrow<HbmTensor<bf16, Chips, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, Chips, m![Out]>>,
{
    type Output = HbmTensor<bf16, Chips, m![Out / ({ Symbol<H> }), Rows, Out % ({ Symbol<H> })]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> Self::Output {
        let mut output = HbmTensor::new();
        let (weight, bias): (
            &HbmTensor<bf16, Chips, m![Out, In]>,
            &HbmTensor<f32, Chips, m![Out]>,
        ) = (self.0.weight.borrow(), self.0.bias.borrow());
        rows::project(device, (weight, bias), input, &mut output);
        output
    }
}

/// Head-major rows in HBM, each head's rows in order, project block by block into HBM; the owned
/// projection runs as its borrowed view.
impl<'x, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>>
    for Biased<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        Affine::new(&self.weight, &self.bias).forward(device, input)
    }
}

impl<'x, 'w, In: AxisName, Out: AxisName, H: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>>
    for Affine<&'w HbmTensor<bf16, Chips, m![Out, In]>, &'w HbmTensor<f32, Chips, m![Out]>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![In / ({ Symbol<H> }), Rows, In % ({ Symbol<H> })]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        rows::project(device, (self.weight, self.bias), input, &mut output);
        output
    }
}

/// BF16 coefficients with an FP32 bias.
pub type Biased<In, Out, Chips = m![1]> =
    Affine<HbmTensor<bf16, Chips, m![Out, In]>, HbmTensor<f32, Chips, m![Out]>>;

/// Rows in HBM project block by block into HBM, each output's bias added to its FP32 sum before
/// the one rounding; the owned projection runs as its borrowed view.
impl<'x, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>> for Biased<In, Out, Chips>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        Affine::new(&self.weight, &self.bias).forward(device, input)
    }
}

impl<'x, 'w, In: AxisName, Out: AxisName, Rows: AxisName, Chips: M>
    Module<&'x HbmTensor<bf16, Chips, m![Rows, In]>>
    for Affine<&'w HbmTensor<bf16, Chips, m![Out, In]>, &'w HbmTensor<f32, Chips, m![Out]>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, Chips, m![Rows, In]>,
    ) -> HbmTensor<bf16, Chips, m![Rows, Out]> {
        let mut output = HbmTensor::new();
        rows::project(device, (self.weight, self.bias), input, &mut output);
        output
    }
}
