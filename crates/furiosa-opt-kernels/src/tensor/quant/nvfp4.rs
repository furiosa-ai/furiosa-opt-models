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
use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Chip;

/// FP32 scalar in the first lane of an eight-element padded vector.
pub type Scale = HbmTensor<f32, Chip, m![1 # 8]>;

/// A [`Scale`] held in memory `Space`.
pub type Held<Space> = <Space as Memory>::Tensor<f32, Chip, m![1 # 8]>;

/// One E4M3 scale for each 16 consecutive inputs of an output row.
pub type Scales<In, Out> = m![Out, In / 16];

/// A tensor scale that divides each restored coefficient before its one BF16 rounding.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct EarlyScale;

/// A tensor scale that multiplies the reduced FP32 sum once.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct LateScale;

/// A tensor scale that divides the reduced FP32 sum once.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct SummedScale;

/// The contract of a weight's one FP32 tensor scale: inputs enter in form `A`, and `Mode` says
/// where the scale applies.
#[derive(DeviceSend)]
pub struct GlobalScale<A, Mode, Space: Memory = Hbm> {
    /// The form inputs enter the contraction in.
    pub input: A,
    /// The tensor scale, applied as `Mode` says.
    pub scale: Held<Space>,
    mode: PhantomData<Mode>,
}

impl<A, Mode, Space: Memory> GlobalScale<A, Mode, Space> {
    pub const fn new(input: A, scale: Held<Space>) -> Self {
        Self {
            input,
            scale,
            mode: PhantomData,
        }
    }
}

impl<A: fmt::Debug, Mode, Space: Memory> fmt::Debug for GlobalScale<A, Mode, Space>
where
    Held<Space>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GlobalScale")
            .field("input", &self.input)
            .field("scale", &self.scale)
            .field("mode", &self.mode)
            .finish()
    }
}

/// Each coefficient restored to `code * block scale / scale` before its one BF16 rounding, inputs
/// in form `A`: `scale` is a compressed-tensors checkpoint's `weight_global_scale`.
pub type Early<A, Space = Hbm> = GlobalScale<A, EarlyScale, Space>;

/// The reduced FP32 sum times the tensor scales once, inputs in form `A`: the scale is
/// `input_scale * weight_scale_2` for [`W4A4`] inputs, `weight_scale_2` for [`W4A16`] ones.
pub type Late<A, Space = Hbm> = GlobalScale<A, LateScale, Space>;

/// The reduced FP32 sum divided once by the tensor scale [`Early`] divides each coefficient by,
/// inputs in form `A`. Experimental: one row at a time, the live rows of a launch a todo.
#[doc(hidden)]
pub type Summed<A, Space = Hbm> = GlobalScale<A, SummedScale, Space>;

/// BF16 inputs, which enter the contraction as they are.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend)]
pub struct W4A16;

/// Inputs quantized at run time as the weights are, under FP32 scalars derived from a
/// checkpoint's input scale: its calibrated input maximum over 6 x 448.
#[derive(DeviceSend)]
pub struct W4A4<Space: Memory = Hbm> {
    /// `1 / input_scale`: block scales are E4M3 in these units.
    pub global: Held<Space>,
    /// `1 / global`, which returns a block scale to input units.
    pub restore: Held<Space>,
}

impl<Space: Memory> fmt::Debug for W4A4<Space>
where
    Held<Space>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("W4A4")
            .field("global", &self.global)
            .field("restore", &self.restore)
            .finish()
    }
}
