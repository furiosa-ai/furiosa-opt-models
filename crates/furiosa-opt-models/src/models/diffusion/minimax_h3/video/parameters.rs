//! Checkpoint conversions and compositions over existing video-decoder numerical leaves.

use core::borrow::Borrow;
use core::marker::PhantomData;

use super::{EPSILON, Hidden};
use crate::load::{Checkpoint, Children, Context, Load, LoadError};
use crate::ops::linear::{self, Unrounded};
use crate::ops::normalization::LayerNorm;
use crate::ops::pointwise::gated;
use crate::tensor::axis::Single;
use crate::tensor::form::rounded::{Bf16Rounded, round_f32};
use crate::tensor::memory::residency::Residency;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;

/// BF16 `[Out, In]` weights and a BF16-rounded FP32 `[Out]` bias.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T, B))]
pub struct Dense<In: AxisName, Out: AxisName, C: M, T, B> {
    pub weight: T,
    pub bias: Bf16Rounded<C, m![Out], B>,
    shape: PhantomData<fn() -> (In, Out, C)>,
}

impl<I, In: AxisName, Out: AxisName, C: M, T, B> !Op<I> for Dense<In, Out, C, T, B> {}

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

impl<I, O, E, In: AxisName, Out: AxisName, C: M, T, B> Module<I, E, &mut ()>
    for Dense<In, Out, C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, C, m![Out]>>,
    for<'a> View<'a, In, Out, C>: Op<I, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, _: E, _: &mut (), input: I) -> O {
        Op::forward(&self.view(), device, input)
    }
}

impl<'a, In: AxisName, Out: AxisName, C: M, T, B> Load<&'a Checkpoint> for Dense<In, Out, C, T, B>
where
    T: Load<&'a Checkpoint>,
    Bf16Rounded<C, m![Out], B>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            let mut children = Children::default();
            let weight = children.ask(cx.field("weight", "weight", |cx| {
                check_shape(cx, source, &[Out::SIZE, In::SIZE])?;
                T::load(cx, source)
            }))?;
            let bias =
                children.ask(cx.field("bias", "bias", |cx| Bf16Rounded::load(cx, source)))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}

impl<'t, 's, In: AxisName, Out: AxisName, C: M, T, B>
    Load<(&'t mut Dense<In, Out, C, T, B>, &'s Checkpoint)> for &'t mut Dense<In, Out, C, T, B>
where
    for<'u> &'u mut T: Load<(&'u mut T, &'s Checkpoint)>,
    for<'u> &'u mut Bf16Rounded<C, m![Out], B>:
        Load<(&'u mut Bf16Rounded<C, m![Out], B>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, source): (Self, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            cx.field("weight", "weight", |cx| {
                check_shape(cx, source, &[Out::SIZE, In::SIZE])?;
                <&mut T as Load<_>>::load(cx, (&mut into.weight, source))
            })?;
            cx.field("bias", "bias", |cx| {
                <&mut Bf16Rounded<C, m![Out], B> as Load<_>>::load(cx, (&mut into.bias, source))
            })
            .map(drop)
        })?;
        Ok(into)
    }
}

/// The same converted affine parameters, evaluated by public `Unrounded` into FP32 rows.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(T, B))]
pub struct Readout<In: AxisName, Out: AxisName, C: M, T, B>(pub Dense<In, Out, C, T, B>);

impl<I, In: AxisName, Out: AxisName, C: M, T, B> !Op<I> for Readout<In, Out, C, T, B> {}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M, T, B, E>
    Module<&HbmTensor<bf16, C, m![R, In]>, E, &mut ()> for Readout<In, Out, C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    B: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    type Output = HbmTensor<f32, C, m![R, Out]>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        input: &HbmTensor<bf16, C, m![R, In]>,
    ) -> Self::Output {
        let readout: Unrounded<In, Out, C, _, _> = Unrounded(self.0.view(), PhantomData);
        Op::forward(&readout, device, input)
    }
}

/// Learned per-feature scale, stored as the shared FP32 residual add's single-row gate.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(T))]
pub struct Scale<C: M, T> {
    #[load(rename = "")]
    pub weight: Bf16Rounded<C, m![Hidden], T, Gate>,
}

impl<I, C: M, T> !Op<I> for Scale<C, T> {}

impl<C: M, T, E> Module<(&super::Residual<C>, &super::Normalized<C>), E, &mut ()> for Scale<C, T>
where
    T: Borrow<HbmTensor<f32, C, Gate>>,
{
    type Output = super::Residual<C>;

    fn forward(
        &self,
        device: &mut Device,
        _: E,
        _: &mut (),
        (input, branch): (&super::Residual<C>, &super::Normalized<C>),
    ) -> Self::Output {
        Op::forward(&gated::Add, device, (input, branch, self.weight.borrow()))
    }
}

/// The final LayerNorm, with source BF16 rounding and a replicated generated epsilon.
#[derive(DeviceSend, Load, Residency)]
#[load(tree)]
#[residency(children(T, E))]
pub struct FinalNorm<C: M, T, E> {
    pub norm: LayerNorm<T, E, EPSILON>,
    shape: PhantomData<fn() -> C>,
}

impl<I, C: M, T, E> !Op<I> for FinalNorm<C, T, E> {}

impl<C: M, T, E, Env> Module<&super::Residual<C>, Env, &mut ()> for FinalNorm<C, T, E>
where
    T: Borrow<HbmTensor<bf16, C, m![Hidden]>>,
    E: Borrow<HbmTensor<f32, C, m![1]>>,
{
    type Output = super::Normalized<C>;

    fn forward(
        &self,
        device: &mut Device,
        _: Env,
        _: &mut (),
        input: &super::Residual<C>,
    ) -> Self::Output {
        let weight: &HbmTensor<bf16, C, m![Hidden]> = self.norm.weight.borrow();
        let bias: &HbmTensor<bf16, C, m![Hidden]> = self.norm.bias.borrow();
        let epsilon: &HbmTensor<f32, C, m![1]> = self.norm.epsilon.borrow();
        let norm: LayerNorm<_, _, EPSILON> = LayerNorm::new(weight, bias, epsilon);
        Module::forward(&norm, device, (), &mut (), input)
    }
}

impl<'a, C: M, T, E> Load<&'a Checkpoint> for FinalNorm<C, T, E>
where
    LayerNorm<T, E, EPSILON>: Load<&'a Checkpoint>,
{
    fn load(context: &mut Context<'_>, source: &'a Checkpoint) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            cx.field("norm", "", |cx| {
                check_norm_shapes(cx, source)?;
                Ok(Self {
                    norm: LayerNorm::load(cx, source)?,
                    shape: PhantomData,
                })
            })
        })
    }
}

impl<'t, 's, C: M, T, E> Load<(&'t mut FinalNorm<C, T, E>, &'s Checkpoint)>
    for &'t mut FinalNorm<C, T, E>
where
    for<'u> &'u mut LayerNorm<T, E, EPSILON>:
        Load<(&'u mut LayerNorm<T, E, EPSILON>, &'s Checkpoint)>,
{
    fn load(
        context: &mut Context<'_>,
        (into, source): (Self, &'s Checkpoint),
    ) -> Result<Self, LoadError> {
        context.checkpoint(source, |cx| {
            cx.field("norm", "", |cx| {
                check_norm_shapes(cx, source)?;
                <&mut LayerNorm<T, E, EPSILON> as Load<_>>::load(cx, (&mut into.norm, source))
                    .map(drop)
            })
        })?;
        Ok(into)
    }
}

/// A feature scale represented as one row for the public gated residual add.
pub type Gate = m![Single, Hidden];

fn check_norm_shapes(context: &mut Context<'_>, source: &Checkpoint) -> Result<(), LoadError> {
    context.field("weight", "weight", |cx| {
        check_shape(cx, source, &[Hidden::SIZE])
    })?;
    context.field("bias", "bias", |cx| {
        check_shape(cx, source, &[Hidden::SIZE])
    })
}

/// Require the stored dimensions exactly. The leaf accounts for missing tensors in updates.
fn check_shape(
    context: &mut Context<'_>,
    source: &Checkpoint,
    shape: &[usize],
) -> Result<(), LoadError> {
    match context.header(source) {
        Ok((name, (_, stored))) if stored != shape => Err(LoadError::InvalidData {
            name,
            reason: format!("shape {stored:?}, the leaf holds {shape:?}"),
        }),
        Ok(_) | Err(LoadError::Missing(_)) => Ok(()),
        Err(error) => Err(error),
    }
}

/// Validate stored shapes, read FP32 values and round through BF16 back to FP32.
pub(super) fn rounded(
    source: &Checkpoint,
    context: &mut Context<'_>,
    shape: &[usize],
) -> Result<Vec<f32>, LoadError> {
    context
        .floats(source, shape)
        .map(|values| values.into_iter().map(round_f32).collect())
}

/// Split FP32 into a BF16 high part and a rounded BF16 residual.
#[inline]
pub(super) fn split(value: f32) -> [bf16; 2] {
    let high = bf16::from_f32(value);
    let low = bf16::from_f32(value - high.to_f32());
    [high, low]
}
