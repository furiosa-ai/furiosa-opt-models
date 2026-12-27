//! Checkpoint conversions and compositions over existing video-decoder numerical leaves.

use core::borrow::Borrow;
use core::marker::PhantomData;

use super::{EPSILON, Hidden};
use crate::Module;
use crate::ops::functional::linear::{self, Unrounded};
use crate::ops::functional::normalization::LayerNorm;
use crate::ops::functional::pointwise::gated;
use crate::tensor::axis::Single;
use crate::tensor::form::rounded::Bf16Rounded;
use furiosa_opt_std::prelude::*;

/// BF16 `[Out, In]` weights and a BF16-rounded FP32 `[Out]` bias.
#[derive(DeviceSend)]
pub struct Dense<In: AxisName, Out: AxisName, C: M, T, B> {
    pub weight: T,
    pub bias: Bf16Rounded<C, m![Out], B>,
    pub shape: PhantomData<fn() -> (In, Out, C)>,
}

type View<'a, In, Out, C> =
    linear::Affine<&'a HbmTensor<bf16, C, m![Out, In]>, &'a HbmTensor<f32, C, m![Out]>>;

impl<In: AxisName, Out: AxisName, C: M, T, B> Dense<In, Out, C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    /// Lend the exact ordinary affine form used by both row-major and head-major projections.
    pub fn view(&self) -> View<'_, In, Out, C> {
        linear::Affine::new(self.weight.borrow(), self.bias.borrow())
    }
}

impl<I, O, In: AxisName, Out: AxisName, C: M, T, B> Module<I> for Dense<In, Out, C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, C, m![Out]>>,
    for<'a> View<'a, In, Out, C>: Module<I, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        self.view().forward(device, input)
    }
}

/// The same converted affine parameters, evaluated by public `Unrounded` into FP32 rows.
#[derive(DeviceSend)]
pub struct Readout<In: AxisName, Out: AxisName, C: M, T, B>(pub Dense<In, Out, C, T, B>);

impl<In: AxisName, Out: AxisName, R: AxisName, C: M, T, B> Module<&HbmTensor<bf16, C, m![R, In]>>
    for Readout<In, Out, C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    type Output = HbmTensor<f32, C, m![R, Out]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, C, m![R, In]>) -> Self::Output {
        let readout: Unrounded<In, Out, C, _, _> = Unrounded(self.0.view(), PhantomData);
        readout.forward(device, input)
    }
}

/// Learned per-feature scale, stored as the shared FP32 residual add's single-row gate.
#[derive(DeviceSend)]
pub struct Scale<C: M, T> {
    pub weight: Bf16Rounded<C, m![Hidden], T, Gate>,
}

impl<C: M, T> Module<(&super::Residual<C>, &super::Normalized<C>)> for Scale<C, T>
where
    T: Borrow<HbmTensor<f32, C, Gate>>,
{
    type Output = super::Residual<C>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch): (&super::Residual<C>, &super::Normalized<C>),
    ) -> Self::Output {
        gated::Add.forward(device, (input, branch, self.weight.borrow()))
    }
}

/// The final LayerNorm, with source BF16 rounding and a replicated generated epsilon.
#[derive(DeviceSend)]
pub struct FinalNorm<C: M, T, E> {
    pub norm: LayerNorm<T, E, EPSILON>,
    pub shape: PhantomData<fn() -> C>,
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

pub(super) fn split(value: f32) -> [bf16; 2] {
    let high = bf16::from_f32(value);
    let low = bf16::from_f32(value - high.to_f32());
    [high, low]
}
