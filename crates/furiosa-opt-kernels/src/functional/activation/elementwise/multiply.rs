//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use std::num::NonZeroUsize;

use furiosa_opt_std::prelude::*;

use super::{Batch, BatchMut, Extent, Rows, Slices, Width, Window};
use crate::Module;
use crate::functional::normalization::{Chunk, Spread};
use crate::functional::scalar;
use crate::primitives::hardware::layout::Single;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;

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

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Multiply;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Window::<S>::combine::<_, true, Chips>(device, left, right)
    }
}

/// Multiply the queries of a positioned query/key pair by the step's FP32 scalar; the keys,
/// and so the cache, keep their values.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct QueryScale;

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
        ((query, key), factor): (
            (HbmTensor<D, Chips, S>, K),
            &'s HbmTensor<f32, Chips, m![Single, 1 # 8]>,
        ),
    ) -> Self::Output {
        (Scale::rows(device, &query, factor), key)
    }
}

/// The query scale `1 + beta * ln(1 + floor(position / original))` of a token, which grows
/// once per `original` positions past the context the model was trained on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Temperature {
    /// Coefficient of the logarithm.
    pub beta: f32,
    /// Positions per step: the context length before extension.
    pub original: NonZeroUsize,
}

impl Temperature {
    /// The scale at a token's sequence position (not its cache slot), computed in FP32 and
    /// rounded to the BF16 the queries are multiplied by.
    pub fn at(&self, position: usize) -> bf16 {
        let steps = (position as f32 / self.original.get() as f32).floor();
        bf16::from_f32(1.0 + self.beta * (1.0 + steps).ln())
    }
}

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct RowScale;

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
        Self::rows(device, input, &self.0)
    }
}

/// `input` times the FP32 scalar in the first cell of `factor`, rounded to `D` once.
impl<F: M, Chips: M + 'static> Scale<HbmTensor<f32, Chips, F>> {
    pub(in crate::functional) fn rows<
        D: CommitScalar<Lane = f32> + FetchCast<f32>,
        S: M + 'static,
    >(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        factor: &HbmTensor<f32, Chips, F>,
    ) -> HbmTensor<D, Chips, S> {
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let input = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                // SAFETY: flattening keeps the element order.
                unsafe { input.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index),
            );
            let scale = contramap::<
                DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]>,
                { Transport::Tdma },
                (),
                _,
            >(device, factor);
            let scale = scalar::register(device, &scale);
            let output = zip_with(
                &mut *device,
                ZipWith::<Rows<f32, S, Chips>>::on(|x, scale| x.mul(scale)),
                (input.view(), &scale),
            );
            let output = output.round_to(&mut device.main);
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    output.view(),
                    result
                        .view_mut()
                        .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
                ),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }
}

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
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
        let value = zip_with(device, ZipWith::<
            Spread<W, R, Chips>,
            Interleave<m![R], m![W % ({ Symbol<Chunk<W>> }) / 8]>,
        >::on(|pair, ()| pair.zip_mul()), (left.value().view(), right.value().view(), ()));
        left.with(value)
    }
}
