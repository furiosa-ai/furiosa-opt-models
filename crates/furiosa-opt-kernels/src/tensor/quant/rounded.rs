//! FP32 storage with coefficients rounded to BF16 precision.

use core::borrow::Borrow;
use core::fmt;
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};

/// A tensor whose FP32 storage holds BF16-rounded values, held in memory `Space`.
/// `S` is the logical element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend)]
pub struct Bf16Rounded<C: M + 'static, S: M + 'static, Space: Memory = Hbm, E: M + 'static = S>(
    pub Space::Tensor<f32, C, E>,
    PhantomData<fn() -> (C, S, E)>,
);

impl<C: M + 'static, S: M + 'static, Space: Memory, E: M + 'static> Bf16Rounded<C, S, Space, E> {
    /// Holds `tensor`, whose values are already rounded to BF16.
    pub const fn new(tensor: Space::Tensor<f32, C, E>) -> Self {
        Self(tensor, PhantomData)
    }
}

impl<C: M + 'static, S: M + 'static, Space: Memory, E: M + 'static> fmt::Debug
    for Bf16Rounded<C, S, Space, E>
where
    Space::Tensor<f32, C, E>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Bf16Rounded").field(&self.0).finish()
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, Space: Memory> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, Space, E>
where
    Space::Tensor<f32, C, E>: Borrow<HbmTensor<f32, C, E>>,
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}
