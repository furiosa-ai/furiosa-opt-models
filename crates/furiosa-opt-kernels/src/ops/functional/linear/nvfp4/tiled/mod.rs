//! W4A16 weights as a schedule stores them: packed codes and block scales in its own slice order, and
//! a late FP32 tensor scale.

use crate::tensor::{
    form::{BlockScaled, nvfp4},
    memory::{Hbm, Memory},
    parallel::Chip,
};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// The block-scaled form over a schedule's packed storage mapping.
/// Canonical checkpoint tensors are transposed by the host upload, never at runtime.
pub type Weights<I, O, W, B, X = Hbm> = BlockScaled<
    I,
    O,
    f4e2m1,
    f8e4m3,
    nvfp4::Scales<I, O>,
    Scales<X>,
    Chip,
    <X as Memory>::Tensor<f4e2m1, Chip, W>,
    Blocks<I, O, B, X>,
>;

/// A scale per 16 canonical input features, uploaded into a kernel's storage mapping.
/// The explicit source shape avoids inferring checkpoint axes from a partitioned mapping.
#[derive(DeviceSend)]
pub struct Blocks<I: AxisName, O: AxisName, B: M + 'static, X: Memory = Hbm> {
    pub tensor: X::Tensor<f8e4m3, Chip, B>,
    pub shape: PhantomData<fn() -> (I, O)>,
}

impl<I: AxisName, O: AxisName, B: M + 'static, X: Memory> Blocks<I, O, B, X> {
    pub(crate) fn new(tensor: X::Tensor<f8e4m3, Chip, B>) -> Self {
        Self {
            tensor,
            shape: PhantomData,
        }
    }
}

/// Only the weight tensor scale participates in W4A16 arithmetic. Input calibration is
/// validated when loading and discarded; activations and cached keys/values remain BF16.
#[derive(DeviceSend)]
pub struct Scales<X: Memory = Hbm> {
    pub output: nvfp4::Held<X>,
}
