//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use super::{Batch, BatchMut, Extent, Rows, Slices, Width, Window};
use crate::functional::normalization::{Chunk, Spread};
use crate::functional::scalar;
use crate::primitives::hardware::layout::Single;
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Transport, ZipWith, contramap, zip_with};
use crate::tensor::live::Live;
use furiosa_opt_std::prelude::*;
use std::num::NonZeroUsize;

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

/// Elementwise product of two tensors of one shape.
pub fn multiply<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>(
    device: &mut Device,
    left: &HbmTensor<D, Chips, S>,
    right: &HbmTensor<D, Chips, S>,
) -> HbmTensor<D, Chips, S> {
    Window::<S>::combine::<_, true, Chips>(device, left, right)
}

/// The queries multiplied by `factor`; the keys pass through.
pub fn scale_queries<
    D: CommitScalar<Lane = f32> + FetchCast<f32>,
    S: M + 'static,
    K,
    Chips: M + 'static,
>(
    device: &mut Device,
    (query, key): (HbmTensor<D, Chips, S>, K),
    factor: &HbmTensor<f32, Chips, m![Single, 1 # 8]>,
) -> (HbmTensor<D, Chips, S>, K) {
    (scale_elements(device, &query, factor), key)
}

/// Every element multiplied by the one factor.
pub(crate) fn scale_elements<
    F: M,
    Chips: M + 'static,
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

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
pub fn multiply_rows<W: AxisName, R: AxisName, Chips: M + 'static>(
    device: &mut Device,
    left: &Live<Spread<W, R, Chips>, R>,
    right: &Live<Spread<W, R, Chips>, R>,
) -> Live<Spread<W, R, Chips>, R> {
    let value = zip_with(
        device,
        ZipWith::<Spread<W, R, Chips>, Interleave<m![R], m![W % ({ Symbol<Chunk<W>> }) / 8]>>::on(
            |pair, ()| pair.zip_mul(),
        ),
        (left.value().view(), right.value().view(), ()),
    );
    left.with(value)
}
