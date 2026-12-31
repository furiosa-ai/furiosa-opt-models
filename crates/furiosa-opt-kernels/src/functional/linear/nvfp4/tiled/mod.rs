//! W4A16 weights as a schedule stores them: packed codes and block scales in its own slice order, and
//! a late FP32 tensor scale.

use crate::tensor::Chip;
use crate::tensor::memory::{Dram, Memory};
use crate::tensor::quantization::{
    Activations, Quantization, ScalePoint, Scaled, TensorScale, WeightShape,
};
use furiosa_opt_std::prelude::*;

/// The block-scaled form over a schedule's packed storage mapping.
/// Canonical checkpoint tensors are transposed by the host upload, never at runtime.
pub type Weights<I, O, W, B, X = Dram> = Scaled<
    <X as Memory>::Tensor<f4e2m1, Chip, W>,
    <X as Memory>::Tensor<f8e4m3, Chip, B>,
    { Quantization::nvfp4(Activations::Bf16, ScalePoint::Late) },
    (TensorScale<X>, WeightShape<I, O>),
>;
