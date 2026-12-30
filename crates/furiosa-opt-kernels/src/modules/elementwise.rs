//! Elementwise layers: sums, products, scales, casts and ranges.

use crate::Module;
use crate::functional::activation::elementwise::cast::ConvertTo;
use crate::functional::activation::elementwise::multiply::scale_elements;
use crate::functional::activation::elementwise::{Rows, add, cast, clamp, multiply, rescale};
use crate::functional::normalization::Spread;
use crate::functional::normalization::span::Owned;
use crate::functional::rotary::HeadRows;
use crate::functional::{F32, rotary};
use crate::primitives::hardware::layout::Single;
use crate::tensor::Chip;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Elementwise sum of two tensors in the same layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Add;

impl<'a, 'b, Chips: M, Cluster: M, Slice: M, E: M + 'static>
    Module<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
    )> for Add
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
        ),
    ) -> Self::Output {
        add::add_views(device, left, right)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add
{
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        add::add_pair(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Add
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        add::add_elements(device, left, right)
    }
}

impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Spread<Hidden, Rows, Chips>,
        &'y Spread<Hidden, Rows, Chips>,
    )> for Add
{
    type Output = Spread<Hidden, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Spread<Hidden, Rows, Chips>,
            &'y Spread<Hidden, Rows, Chips>,
        ),
    ) -> Self::Output {
        add::add_spread(device, lhs, rhs)
    }
}

/// Both terms are the same rows of one launch, all of them or one span; the sum keeps their live
/// rows.
impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
        &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
    )> for Add
{
    type Output = Live<Spread<Hidden, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
            &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
        ),
    ) -> Self::Output {
        lhs.with(self.forward(device, (lhs.value(), rhs.value())))
    }
}

impl<Width: AxisName, Rows: AxisName, R: AxisName, Chips: M + 'static>
    Module<(
        &Live<Owned<Width, Rows, Chips>, R>,
        &Live<Owned<Width, Rows, Chips>, R>,
    )> for Add
{
    type Output = Live<Owned<Width, Rows, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &Live<Owned<Width, Rows, Chips>, R>,
            &Live<Owned<Width, Rows, Chips>, R>,
        ),
    ) -> Self::Output {
        add::add_spans(device, lhs, rhs)
    }
}

/// Convert elements to `D` while retaining every logical and physical axis.
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Convert<D>(pub PhantomData<D>);

impl<D> Convert<D> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D> Default for Convert<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<In: Scalar, Out: Scalar, Width: AxisName, Rows: AxisName>
    Module<&HbmTensor<In, m![1], m![Rows, Width]>> for Convert<Out>
{
    type Output = HbmTensor<Out, m![1], m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<In, m![1], m![Rows, Width]>) -> Self::Output {
        todo!("NPU element conversion, with identity conversion elided")
    }
}

impl<In: ConvertTo<Out>, Out: Scalar, Chips: M, K: M, S: M, E: M + 'static>
    Module<DmTensor<In, Chips, K, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, Chips, K, S, E>;

    fn forward(&self, device: &mut Device, input: DmTensor<In, Chips, K, S, E>) -> Self::Output {
        In::convert_to(device, input)
    }
}

impl<
    'a,
    In: CommitScalar<Lane = f32> + FetchCast<f32>,
    Out: CommitScalar<Lane = f32> + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
> Module<&'a DmTensor<In, X, C, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<In, X, C, S, E>) -> Self::Output {
        cast::convert_rows::<In, Out, X, C, S, E>(device, input)
    }
}

/// `min(max(x, Lower), Upper)` with [`F32`] bounds, preserving any input chip mapping.
#[derive(DeviceSend, Transfer)]
pub struct Clamp<Lower, Upper>(pub PhantomData<(Lower, Upper)>);

impl<Lower, Upper> Clone for Clamp<Lower, Upper> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Lower, Upper> Copy for Clamp<Lower, Upper> {}

impl<Lower, Upper> Default for Clamp<Lower, Upper> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    S: M + 'static,
    Chips: M,
    const LOWER: usize,
    const UPPER: usize,
> Module<&HbmTensor<D, Chips, S>> for Clamp<F32<LOWER>, F32<UPPER>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        clamp::clamp::<D, S, Chips, LOWER, UPPER>(device, input)
    }
}

/// Convert decoded image values from [-1, 1] into bounded [0, 1] samples.
#[derive(Clone, Copy, DeviceSend, Transfer)]
pub struct Denormalize;

/// Apply elementwise `input * scale + shift` with scalar broadcast.
#[derive(DeviceSend)]
pub struct Rescale {
    /// Multiplicative scalar.
    pub scale: HbmTensor<f32, m![1], m![1]>,
    /// Additive scalar.
    pub shift: HbmTensor<f32, m![1], m![1]>,
}

impl<S: M + 'static> Module<&HbmTensor<f32, m![1], S>> for Denormalize {
    type Output = HbmTensor<f32, m![1], S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<f32, m![1], S>) -> Self::Output {
        rescale::denormalize(device, input)
    }
}

impl<S: M> Module<&HbmTensor<f32, m![1], S>> for Rescale {
    type Output = HbmTensor<f32, m![1], S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], S>) -> Self::Output {
        todo!("NPU elementwise input * scale + shift with scalar broadcast")
    }
}

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Multiply;

/// Multiply the queries of a positioned query/key pair by the step's FP32 scalar; the keys,
/// and so the cache, keep their values.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct QueryScale;

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct RowScale;

/// Multiply a single-chip tensor by an FP32 scalar; the kernel requires eight padded cells.
#[derive(DeviceSend, Transfer)]
pub struct Scale<Factor = HbmTensor<f32, m![1], m![1]>>(pub Factor);

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Scale
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        multiply::multiply(device, left, right)
    }
}

impl<'s, D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, K, Chips: M + 'static>
    Module<(
        (HbmTensor<D, Chips, S>, K),
        &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
    )> for QueryScale
{
    type Output = (HbmTensor<D, Chips, S>, K);

    fn forward(
        &self,
        device: &mut Device,
        (heads, factor): (
            (HbmTensor<D, Chips, S>, K),
            &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
        ),
    ) -> Self::Output {
        multiply::scale_queries(device, heads, factor)
    }
}

impl<D: Scalar, Rows: AxisName, Width: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows]>,
    )> for RowScale
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU multiplication by one scalar per row")
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Scale<HbmTensor<f32, Chips, m![1 # 8]>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        scale_elements(device, input, &self.0)
    }
}

impl<'x, 'y, W: AxisName, R: AxisName, Chips: M + 'static>
    Module<(
        &'x Live<Spread<W, R, Chips>, R>,
        &'y Live<Spread<W, R, Chips>, R>,
    )> for Multiply
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            &'x Live<Spread<W, R, Chips>, R>,
            &'y Live<Spread<W, R, Chips>, R>,
        ),
    ) -> Self::Output {
        multiply::multiply_rows(device, left, right)
    }
}

impl<'s, Head: AxisName, Rows: AxisName, Slice: M, Query: AxisName, K>
    crate::Module<(
        (HeadRows<Rows, Slice, Query, Head>, K),
        &'s HbmTensor<f32, Chip, m![Rows, 1 # 8]>,
    )> for QueryScale
{
    type Output = (HeadRows<Rows, Slice, Query, Head>, K);

    fn forward(
        &self,
        device: &mut Device,
        (heads, factors): (
            (HeadRows<Rows, Slice, Query, Head>, K),
            &'s HbmTensor<f32, Chip, m![Rows, 1 # 8]>,
        ),
    ) -> Self::Output {
        rotary::scale_live_queries(device, heads, factors)
    }
}
