//! Quantized weights over live rows, and the input quantizers their contractions take.

use crate::Module;
use crate::functional::linear::fp8::rows::Rows;
use crate::functional::linear::fp8::rows::Weight;
use crate::functional::linear::nvfp4::Half;
use crate::functional::linear::nvfp4::rows;
use crate::functional::linear::nvfp4::rows::Staged;
use crate::functional::linear::{fp8, nvfp4};
use crate::tensor::live::Live;
use crate::tensor::quantization::InputScales;
use furiosa_opt_std::prelude::*;

impl<I: AxisName, O: AxisName, R: AxisName> Module<(Live<(), R>, &Rows<R, I>)> for Weight<I, O> {
    type Output = Rows<R, O>;

    fn forward(&self, device: &mut Device, (_, input): (Live<(), R>, &Rows<R, I>)) -> Self::Output {
        fp8::rows::project_live(device, input, &self.codes, &self.scales)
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
        nvfp4::quantize_half(device, input, &self.global, &self.restore)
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
        rows::quantize_rows(device, live, rows, &self.global, &self.restore)
    }
}
