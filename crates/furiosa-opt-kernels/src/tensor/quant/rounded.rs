//! FP32 storage with coefficients rounded to BF16 precision.

use core::borrow::Borrow;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};

/// A tensor whose FP32 storage holds BF16-rounded values, held in memory `X`.
/// `S` is the logical element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend)]
pub struct Bf16Rounded<C: M + 'static, S: M + 'static, X: Memory = Hbm, E: M + 'static = S>(
    pub X::Tensor<f32, C, E>,
    pub PhantomData<fn() -> (C, S, E)>,
);

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Borrow<HbmTensor<f32, C, E>>,
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}
