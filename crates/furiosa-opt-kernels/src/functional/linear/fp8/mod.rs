//! E4M3 weights, named by the granularity of their scales.

use crate::tensor::memory::{Dram, Memory};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{Chip, prelude::*};
use std::marker::PhantomData;

/// FP32 tensor scale in the first lane of an eight-element padded vector.
pub type Scale<Chips = Chip> = HbmTensor<f32, Chips, m![1 # 8]>;

/// Codes in [output, input] order under one FP32 weight scale per output channel, held in memory
/// `X`.
pub(crate) type ChannelScaled<In, Out, X = Dram> = Scaled<
    <X as Memory>::Tensor<f8e4m3, Chip, m![Out, In]>,
    <X as Memory>::Tensor<f32, Chip, m![Out, 1 # 8]>,
    { Quantization::Fp8Channel },
>;

/// E4M3 coefficients in [output, input] order under static tensor scales, whose sums round to `D`:
/// the first scale restores weight units, and the second quantizes the features and restores theirs.
pub type TensorWeight<I, Out, D = bf16> = Scaled<
    HbmTensor<f8e4m3, Chip, m![Out, I]>,
    Scale,
    { Quantization::Fp8Tensor },
    (Scale, PhantomData<D>),
>;
