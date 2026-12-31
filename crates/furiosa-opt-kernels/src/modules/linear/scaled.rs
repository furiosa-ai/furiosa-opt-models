//! Quantized weights as projections of themselves without a bias, and the input quantizers their
//! contractions take.

use crate::Module;
use crate::functional::linear::nvfp4::Half;
use crate::functional::linear::nvfp4::rows::Staged;
use crate::functional::linear::{self, linear};
use crate::functional::quantization::quantize;
use crate::tensor::live::Live;
use crate::tensor::quantization::{InputScales, Quantization, Scaled};
use furiosa_opt_std::prelude::*;

impl<X, Y, Codes, Scales, const Q: Quantization, Extra> Module<X>
    for Scaled<Codes, Scales, Q, Extra>
where
    for<'a> (X, &'a Self, &'a ()): linear::Linear<Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: X) -> Y {
        linear(device, (input, self, &()))
    }
}

/// BF16 inputs enter the contraction as they are.
impl<I: AxisName> Module<Half<I>> for () {
    type Output = Half<I>;

    fn forward(&self, _: &mut Device, input: Half<I>) -> Half<I> {
        input
    }
}

impl<I: AxisName> Module<Half<I>> for InputScales {
    type Output = Half<I>;

    fn forward(&self, device: &mut Device, input: Half<I>) -> Self::Output {
        quantize(device, (input, self))
    }
}

/// BF16 rows enter the contraction as they are.
impl<I: AxisName, O: AxisName, R: AxisName> Module<(Live<(), R>, Staged<I, O, R>)> for () {
    type Output = Staged<I, O, R>;

    fn forward(&self, _: &mut Device, (_, rows): (Live<(), R>, Staged<I, O, R>)) -> Self::Output {
        rows
    }
}

impl<I: AxisName, O: AxisName, R: AxisName> Module<(Live<(), R>, Staged<I, O, R>)> for InputScales {
    type Output = Staged<I, O, R>;

    fn forward(
        &self,
        device: &mut Device,
        (live, rows): (Live<(), R>, Staged<I, O, R>),
    ) -> Self::Output {
        quantize(device, (live, rows, self))
    }
}
