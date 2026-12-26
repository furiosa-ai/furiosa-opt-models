//! The NVFP4 contracts of a [`BlockScaled`](super::BlockScaled) weight: E2M1 codes under one E4M3
//! scale per 16 inputs and an FP32 tensor scale, restored before the contraction.
//!
//! - Code times block scale is exact in BF16. The tensor scale divides each restored coefficient
//!   before its one BF16 rounding ([`Early`]), or multiplies the reduced FP32 sum once ([`Late`]),
//!   as a block-scaled FP4 product does. [`Summed`], an experimental contract, reads an early
//!   checkpoint's tensor scale and divides the reduced FP32 sum by it, so no coefficient rounds.
//! - [`W4A4`] inputs quantize as the weights do: a 16-input block's E4M3 scale comes from its
//!   largest magnitude under the input's FP32 tensor scale, and its codes round to nearest even,
//!   bit for bit as the reference quantizer `ref_nvfp4_quant` does. [`W4A16`] inputs stay BF16.
//!
//! Source: <https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py>.

use core::fmt;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

/// FP32 scalar in the first lane of an eight-element padded vector.
pub type Scale = HbmTensor<f32, Chip, m![1 # 8]>;

/// A [`Scale`] held in memory `X`.
pub type Held<X> = <X as Memory>::Tensor<f32, Chip, m![1 # 8]>;

/// One E4M3 scale for each 16 consecutive inputs of an output row.
pub type Scales<In, Out> = m![Out, In / 16];

/// Each restored coefficient divided by the tensor scale before its one BF16 rounding, inputs in
/// form `A`: a compressed-tensors checkpoint's `weight_global_scale`.
#[derive(DeviceSend)]
pub struct Early<A, X: Memory = Hbm> {
    /// The form inputs enter the contraction in.
    pub input: A,
    /// The coefficients' tensor scale: a coefficient restores to `code * block scale / global`.
    pub global: Held<X>,
}

impl<A: fmt::Debug, X: Memory> fmt::Debug for Early<A, X>
where
    Held<X>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Early")
            .field("input", &self.input)
            .field("global", &self.global)
            .finish()
    }
}

/// The reduced FP32 sum divided by the tensor scale once, inputs in form `A`: an early checkpoint's
/// `weight_global_scale` under the late contract's arithmetic. Experimental, and so far for one row
/// at a time, the live rows of a launch a todo: a row projected this way differs from [`Early`]'s
/// in the rounding of each coefficient, which it leaves out.
#[doc(hidden)]
#[derive(DeviceSend)]
pub struct Summed<A, X: Memory = Hbm> {
    /// The form inputs enter the contraction in.
    pub input: A,
    /// The tensor scale the reduced sum divides by: an output is `sum(code * block scale * x) /
    /// global`.
    pub global: Held<X>,
}

impl<A: fmt::Debug, X: Memory> fmt::Debug for Summed<A, X>
where
    Held<X>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Summed")
            .field("input", &self.input)
            .field("global", &self.global)
            .finish()
    }
}

/// The reduced FP32 sum times the tensor scales once, inputs in form `A`.
#[derive(DeviceSend)]
pub struct Late<A, X: Memory = Hbm> {
    /// The form inputs enter the contraction in.
    pub input: A,
    /// Returns the contracted sum to output units: `input_scale * weight_scale_2` for [`W4A4`]
    /// inputs, `weight_scale_2` for [`W4A16`] ones.
    pub output: Held<X>,
}

impl<A: fmt::Debug, X: Memory> fmt::Debug for Late<A, X>
where
    Held<X>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Late")
            .field("input", &self.input)
            .field("output", &self.output)
            .finish()
    }
}

/// BF16 inputs, which enter the contraction as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct W4A16;

/// Inputs quantized at run time as the weights are, under FP32 scalars derived from a
/// checkpoint's input scale: its calibrated input maximum over 6 x 448.
#[derive(DeviceSend)]
pub struct W4A4<X: Memory = Hbm> {
    /// `1 / input_scale`: block scales are E4M3 in these units.
    pub global: Held<X>,
    /// `1 / global`, which returns a block scale to input units.
    pub restore: Held<X>,
}

impl<X: Memory> fmt::Debug for W4A4<X>
where
    Held<X>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("W4A4")
            .field("global", &self.global)
            .field("restore", &self.restore)
            .finish()
    }
}
