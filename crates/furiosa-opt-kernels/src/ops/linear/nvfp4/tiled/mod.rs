//! W4A16 weights as a schedule stores them: packed codes and block scales in its own slice order, and
//! a late FP32 tensor scale.

use crate::tensor::{
    memory::{Hbm, Memory},
    parallel::Chip,
    quant::{BlockScaled, nvfp4},
};
use furiosa_opt_std::prelude::*;

/// The block-scaled form over a schedule's packed storage mapping.
/// Canonical checkpoint tensors are transposed by the host upload, never at runtime.
pub type Weights<I, O, W, B, X = Hbm> = BlockScaled<I, O, f4e2m1, f8e4m3, B, Scales<X>, Chip, X, W>;

/// Only the weight tensor scale participates in W4A16 arithmetic. Input calibration is
/// validated when loading and discarded; activations and cached keys/values remain BF16.
#[derive(DeviceSend)]
pub struct Scales<X: Memory = Hbm> {
    pub output: nvfp4::Held<X>,
}
