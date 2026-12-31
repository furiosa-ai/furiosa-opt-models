//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use super::{Batch, BatchMut, Extent, Mul, Rows, Slices, Width, Window};
use crate::functional::normalization::{Chunk, Spread};
use crate::primitives::zip_with::Interleave;
use crate::primitives::{Map, Transport, ZipWith, contramap, map, zip_with};
use crate::tensor::live::Live;
use crate::tensor::scalar::Repeated;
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
impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M> Mul
    for (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)
{
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        Window::<S>::combine::<_, true, Chips>(device, left, right)
    }
}

/// Every element multiplied by the one factor.
impl<F: M, Chips: M + 'static, D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static> Mul
    for (&HbmTensor<D, Chips, S>, Repeated<&HbmTensor<f32, Chips, F>>)
{
    type Output = HbmTensor<D, Chips, S>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (input, Repeated(factor)) = self;
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let input = contramap::<Rows<D, S, Chips>, { Transport::Tdma }, (), _>(
                device,
                input
                    .view()
                    .relabel::<Chips, m![{ Width<S> }]>()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index),
            );
            let scale = contramap::<
                DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]>,
                { Transport::Tdma },
                (),
                _,
            >(device, factor);
            let scale = contramap::<
                VrfTensor<f32, _, _, _, m![1 # 8]>,
                { Transport::Direct(Tu::Sub) },
                (),
                _,
            >(device, scale.view());
            let output = zip_with(
                &mut *device,
                ZipWith::<Rows<f32, S, Chips>>::on(|x, scale| x.mul(scale)),
                (input.view(), &scale),
            );
            let output = map(&mut *device, Map::<Rows<D, S, Chips>>::round(), output);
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
        result.relabel()
    }
}

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<W: AxisName, R: AxisName, Chips: M + 'static> Mul
    for (&Live<Spread<W, R, Chips>, R>, &Live<Spread<W, R, Chips>, R>)
{
    type Output = Live<Spread<W, R, Chips>, R>;

    #[inline(always)]
    fn execute(self, device: &mut Device) -> Self::Output {
        let (left, right) = self;
        let value = zip_with(
        device,
        ZipWith::<Spread<W, R, Chips>, Interleave<m![R], m![W % ({ Symbol<Chunk<W>> }) / 8]>>::on(
            |pair, ()| pair.zip_mul(),
        ),
        (left.value().view(), right.value().view(), ()),
    );
        left.with(value)
    }
}
