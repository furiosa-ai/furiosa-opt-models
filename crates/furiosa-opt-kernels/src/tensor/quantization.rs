//! Quantized projections: which numbers a weight and its inputs are held in, and the codes, scales
//! and operands that restore them.
//!
//! - A [`Quantization`] is the numerical contract, and [`Scaled`] holds a weight under one: its
//!   codes, one scale for each group of them, and what else restoring them takes.
//! - FP8 codes are E4M3. Under block scales the inputs quantize at run time in groups as wide as a
//!   block, and each block's FP32 sum takes its activation scale, then its weight scale, before
//!   the blocks add up.
//! - NVFP4 codes are E2M1 under one E4M3 scale a group and one FP32 scale a tensor. Code times
//!   group scale is exact in BF16; [`ScalePoint`] says where the tensor scale rounds.
//! - [`Activations::Fp4`] inputs quantize as the weights do, bit for bit as the reference
//!   quantizer `ref_nvfp4_quant` does.
//!
//! Source: <https://github.com/vllm-project/vllm/blob/ee0da84ab9e04ac7610e28580af62c365e898389/vllm/model_executor/layers/quantization/utils/nvfp4_emulation_utils.py>.

use core::fmt;
use core::marker::{ConstParamTy, PhantomData};
use std::str::FromStr;

use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::tensor::memory::{Dram, Memory, Transfer};

/// How a projection's weight and inputs are quantized.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ConstParamTy)]
pub enum Quantization {
    /// E4M3 weights under one FP32 scale a tensor.
    Fp8Tensor,
    /// E4M3 weights under one scale an output channel.
    Fp8Channel,
    /// E4M3 weights under one FP32 scale a block of `group` outputs by `group` inputs.
    Fp8Block { group: usize },
    /// E4M3 weights under one UE8M0 scale a block of `group` outputs by `group` inputs, with
    /// per-`group` UE8M0 E4M3 activations.
    Mxfp8 { group: usize },
    /// E2M1 weights under one UE8M0 scale per `group` inputs of a row, with per-`group` UE8M0
    /// E4M3 activations.
    Mxfp4 { group: usize },
    /// E2M1 weights under one E4M3 scale for `group` inputs of a row and one FP32 tensor scale.
    Nvfp4 {
        group: usize,
        activations: Activations,
        scale: ScalePoint,
    },
}

impl Quantization {
    /// FP8 in the 128 x 128 blocks that checkpoints store.
    pub const FP8_BLOCK: Self = Self::Fp8Block { group: 128 };

    /// MXFP8 in 32 x 32 blocks with UE8M0 scales.
    pub const MXFP8: Self = Self::Mxfp8 { group: 32 };

    /// MXFP4 in 1 x 32 groups with UE8M0 scales.
    pub const MXFP4: Self = Self::Mxfp4 { group: 32 };

    /// NVFP4 in the groups of 16 that checkpoints store.
    pub const fn nvfp4(activations: Activations, scale: ScalePoint) -> Self {
        Self::Nvfp4 {
            group: 16,
            activations,
            scale,
        }
    }

    /// The consecutive inputs that share one scale; a tensor or channel scale has no group.
    pub const fn group(self) -> Option<usize> {
        match self {
            Self::Fp8Block { group }
            | Self::Mxfp8 { group }
            | Self::Mxfp4 { group }
            | Self::Nvfp4 { group, .. } => Some(group),
            Self::Fp8Tensor | Self::Fp8Channel => None,
        }
    }
}

/// The names serving frameworks give the quantizations.
impl fmt::Display for Quantization {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Fp8Tensor => "fp8_per_tensor",
            Self::Fp8Channel => "fp8_per_channel",
            Self::Fp8Block { .. } | Self::Mxfp8 { .. } => "fp8",
            Self::Mxfp4 { .. } => "mxfp4",
            Self::Nvfp4 { .. } => "nvfp4",
        })
    }
}

/// Reads the name of a quantization a load can apply to an unquantized checkpoint.
impl FromStr for Quantization {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        [Self::Fp8Tensor, Self::Fp8Channel]
            .into_iter()
            .find(|quantization| quantization.to_string() == name)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "quantization {name:?} is not fp8_per_tensor or fp8_per_channel"
                ))
            })
    }
}

/// The numbers a projection's inputs enter its contraction in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ConstParamTy)]
pub enum Activations {
    /// BF16, as they are.
    Bf16,
    /// E2M1 codes times E4M3 group scales, quantized at run time as the weights are.
    Fp4,
}

/// Where an FP32 tensor scale applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, ConstParamTy)]
pub enum ScalePoint {
    /// It divides each restored coefficient before that coefficient's one BF16 rounding.
    Early,
    /// It multiplies the reduced FP32 sum once; with quantized inputs it includes their scale.
    Late,
}

/// A weight quantized as `Q`: its codes, their scales, and `Extra`, what else restoring them
/// takes. A form whose codes are rearranged for the device names the weight's [`WeightShape`] there.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Scaled<Codes, Scales, const Q: Quantization, Extra = ()> {
    pub codes: Codes,
    pub scales: Scales,
    pub extra: Extra,
}

impl<Codes: fmt::Debug, Scales: fmt::Debug, const Q: Quantization, Extra: fmt::Debug> fmt::Debug
    for Scaled<Codes, Scales, Q, Extra>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Scaled")
            .field("codes", &self.codes)
            .field("scales", &self.scales)
            .field("extra", &self.extra)
            .finish()
    }
}

/// The `[Out, In]` weight that codes in a device layout hold.
pub type WeightShape<In, Out> = PhantomData<fn() -> (In, Out)>;

/// The scales of a projection whose rows of one head share one scale: none kept, as a head norm of
/// the rows its codes give cancels each head's scale but in epsilon.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, DeviceSend, Transfer)]
pub struct Cancelled;

/// One FP32 weight scale per four output rows and 128 inputs, two blocks of inputs after another: a
/// slice that multiplies a panel of inputs reads its scales as one run, and a row of a pair fills an
/// 8-byte SRAM word. A checkpoint's block scale repeats over the four-row tiles of its block.
pub type BlockScales<In, Out> = m![In / 256, Out / 4, In % 256 / 128];

/// The inputs of a panel of [`CodePanels`].
pub const PANEL: usize = 128;

/// E2M1 codes a panel of 128 inputs after another, each of every output row: a slice that holds some
/// outputs over some panels reads one run a panel.
pub type CodePanels<In, Out> = m![In / 128, Out, In % 128];

/// The E4M3 scales of each 16 inputs of [`CodePanels`], in its order.
pub type ScalePanels<In, Out> = m![In / 128, Out, In % 128 / 16];

/// One scale for each `GROUP` consecutive inputs of an output row.
pub type GroupScales<In, Out, const GROUP: usize = 16> = m![Out, In / { GROUP }];

/// An FP32 scalar in the first lane of an eight-element padded vector, held in memory `X`.
pub type TensorScale<X = Dram> = <X as Memory>::Tensor<f32, m![1], m![1 # 8]>;

/// The FP32 scalars that quantize a projection's inputs, each a `T`. A checkpoint's input scale is
/// its calibrated input maximum over 6 x 448.
#[derive(DeviceSend, Transfer)]
pub struct InputScales<T = TensorScale> {
    /// `1 / input_scale`: group scales are E4M3 in these units.
    pub global: T,
    /// `1 / global`, which returns a group scale to input units.
    pub restore: T,
}

impl<T: fmt::Debug> fmt::Debug for InputScales<T> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("InputScales")
            .field("global", &self.global)
            .field("restore", &self.restore)
            .finish()
    }
}

/// The output rows of one of the `N` projections a weight of `Out` rows holds in order.
pub struct ProjectionPart<Out, const N: usize>(PhantomData<Out>);

impl<Out: AxisName, const N: usize> AxisName for ProjectionPart<Out, N> {
    const NAME: Ident = Ident::new("Part");
    const SIZE: usize = {
        assert!(Out::SIZE.is_multiple_of(N));
        Out::SIZE / N
    };
}
