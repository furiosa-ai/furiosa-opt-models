//! Checkpoint conversions and compositions over existing video-decoder numerical leaves.

use super::{EPSILON, Hidden};
use crate::Module;
use crate::functional::linear::{self, linear};
use crate::modules::elementwise::Add;
use crate::modules::normalization::LayerNorm;
use crate::tensor::layout::Single;
use crate::tensor::memory::{Dram, Memory, Transfer};
use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

/// BF16 `[Out, In]` weights and a BF16-rounded FP32 `[Out]` bias.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Dense<In: AxisName, Out: AxisName, C: M + 'static, X: Memory = Dram> {
    pub weight: X::Tensor<bf16, C, m![Out, In]>,
    pub bias: Bf16Rounded<C, m![Out], X>,
    pub shape: PhantomData<fn() -> (In, Out, C)>,
}

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> fmt::Debug for Dense<In, Out, C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dense").finish_non_exhaustive()
    }
}

impl<I, O, In: AxisName, Out: AxisName, C: M + 'static, X: Memory> Module<I>
    for Dense<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    X::Tensor<f32, C, m![Out]>: Borrow<HbmTensor<f32, C, m![Out]>>,
    for<'a> (
        I,
        &'a HbmTensor<bf16, C, m![Out, In]>,
        &'a HbmTensor<f32, C, m![Out]>,
    ): linear::Linear<Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        linear(device, (input, self.weight.borrow(), self.bias.borrow()))
    }
}

/// The same converted affine parameters, whose sums come out unrounded.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Readout<In: AxisName, Out: AxisName, C: M + 'static, X: Memory = Dram>(
    pub Dense<In, Out, C, X>,
);

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> fmt::Debug for Readout<In, Out, C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Readout").finish_non_exhaustive()
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M + 'static, X: Memory>
    Module<&HbmTensor<bf16, C, m![R, In]>> for Readout<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    X::Tensor<f32, C, m![Out]>: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    type Output = HbmTensor<f32, C, m![R, Out]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, C, m![R, In]>) -> Self::Output {
        let mut output = HbmTensor::new();
        self.0.forward(device, (input, &mut output));
        output
    }
}

/// Learned per-feature scale, stored as the shared FP32 residual add's single-row gate.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Scale<C: M + 'static, X: Memory = Dram> {
    pub weight: Bf16Rounded<C, m![Hidden], X, Gate>,
}

impl<C: M + 'static, X: Memory> fmt::Debug for Scale<C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scale").finish_non_exhaustive()
    }
}

impl<C: M + 'static, X: Memory> Module<(&super::Residual<C>, &super::Normalized<C>)> for Scale<C, X>
where
    X::Tensor<f32, C, Gate>: Borrow<HbmTensor<f32, C, Gate>>,
{
    type Output = super::Residual<C>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch): (&super::Residual<C>, &super::Normalized<C>),
    ) -> Self::Output {
        Add.forward(device, (input, branch, self.weight.borrow()))
    }
}

/// The final LayerNorm, with source BF16 rounding and a replicated generated epsilon.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct FinalNorm<C: M, T, E> {
    pub norm: LayerNorm<T, E, EPSILON>,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, E> fmt::Debug for FinalNorm<C, T, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FinalNorm").finish_non_exhaustive()
    }
}

impl<C: M, T, E> Module<&super::Residual<C>> for FinalNorm<C, T, E>
where
    T: Borrow<HbmTensor<bf16, C, m![Hidden]>>,
    E: Borrow<HbmTensor<f32, C, m![1]>>,
{
    type Output = super::Normalized<C>;

    fn forward(&self, device: &mut Device, input: &super::Residual<C>) -> Self::Output {
        let weight: &HbmTensor<bf16, C, m![Hidden]> = self.norm.weight.borrow();
        let bias: &HbmTensor<bf16, C, m![Hidden]> = self.norm.bias.borrow();
        let epsilon: &HbmTensor<f32, C, m![1]> = self.norm.epsilon.borrow();
        let norm: LayerNorm<_, _, EPSILON> = LayerNorm::new(weight, bias, epsilon);
        norm.forward(device, input)
    }
}

/// A feature scale represented as one row for the public gated residual add.
pub type Gate = m![Single, Hidden];

/// A tensor whose FP32 storage holds BF16-rounded values, held in memory `X`.
/// `S` is the logical element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Bf16Rounded<C: M + 'static, S: M + 'static, X: Memory = Dram, E: M + 'static = S>(
    pub X::Tensor<f32, C, E>,
    PhantomData<fn() -> (C, S, E)>,
);

impl<C: M + 'static, S: M + 'static, X: Memory, E: M + 'static> Bf16Rounded<C, S, X, E> {
    /// Holds `tensor`, whose values are already rounded to BF16.
    pub const fn new(tensor: X::Tensor<f32, C, E>) -> Self {
        Self(tensor, PhantomData)
    }
}

impl<C: M + 'static, S: M + 'static, X: Memory, E: M + 'static> fmt::Debug
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Bf16Rounded").field(&self.0).finish()
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Borrow<HbmTensor<f32, C, E>>,
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}
