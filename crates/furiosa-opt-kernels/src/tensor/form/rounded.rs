//! FP32 storage with coefficients rounded to BF16 precision.

use core::{borrow::Borrow, marker::PhantomData};
use furiosa_opt_std::prelude::*;

/// A tensor whose FP32 storage holds BF16-rounded values.
/// `S` is the logical element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend)]
pub struct Bf16Rounded<C: M, S: M, T, E: M = S>(pub T, pub PhantomData<fn() -> (C, S, E)>);

impl<C: M, S: M, E: M, T: Borrow<HbmTensor<f32, C, E>>> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, T, E>
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}

/// Project an FP32 value onto BF16 precision, retaining the FP32 representation.
pub fn round_f32(value: f32) -> f32 {
    bf16::from_f32(value).to_f32()
}
