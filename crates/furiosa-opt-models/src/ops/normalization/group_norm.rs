//! Normalization of each channel group over its channels and spatial extent.

use crate::schedule::algebra::{Context, Method, PlainEnv, Quant, Transfer};
use crate::tensor::image::Image;
use crate::{Module, Op};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Normalize each channel group over its channels and spatial extent with FP32 statistics.
#[derive(DeviceSend)]
pub struct GroupNorm<Channels: AxisName, Groups: AxisName> {
    /// Learned scale per channel.
    pub weight: HbmTensor<f32, m![1], m![Channels]>,
    /// Learned offset per channel.
    pub bias: HbmTensor<f32, m![1], m![Channels]>,
    /// Device-resident scalar added to each group's variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
    /// Compile-time channel group count; Channels must divide evenly into Groups.
    pub groups: PhantomData<Groups>,
}

impl<Channels: AxisName, Groups: AxisName, H: AxisName, W: AxisName> !Op<&Image<Channels, H, W>>
    for GroupNorm<Channels, Groups>
{
}

impl<
    Channels: AxisName,
    Groups: AxisName,
    H: AxisName,
    W: AxisName,
    const CONTEXT: Context,
    const TRANSFER: Transfer,
    const QUANT: Quant,
> Module<&Image<Channels, H, W>, Method<CONTEXT, TRANSFER, QUANT>, &mut ()>
    for GroupNorm<Channels, Groups>
{
    type Output = Image<Channels, H, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: Method<CONTEXT, TRANSFER, QUANT>,
        _: &mut (),
        _: &Image<Channels, H, W>,
    ) -> Self::Output {
        const {
            assert!(
                matches!(CONTEXT, Context::Main | Context::Sub),
                "GroupNorm executes on Main or Sub"
            );
            assert!(
                matches!(TRANSFER, Transfer::Noop | Transfer::Tdma | Transfer::Hbm),
                "GroupNorm requires Transfer::Noop, Transfer::Tdma, or Transfer::Hbm"
            );
            assert!(
                matches!(QUANT, Quant::Inherit | Quant::Bf16),
                "GroupNorm requires Quant::Inherit or Quant::Bf16"
            );
            assert!(Groups::SIZE > 0 && Channels::SIZE % Groups::SIZE == 0);
        }
        todo!(
            "NPU group normalization with FP32 statistics over each channel group and its spatial extent"
        )
    }
}

impl<Channels: AxisName, Groups: AxisName, H: AxisName, W: AxisName, PlainEnvArg: PlainEnv>
    Module<&Image<Channels, H, W>, PlainEnvArg, &mut ()> for GroupNorm<Channels, Groups>
{
    type Output = Image<Channels, H, W>;

    #[inline(always)]
    fn forward(
        &self,
        device: &mut Device,
        _: PlainEnvArg,
        state: &mut (),
        input: &Image<Channels, H, W>,
    ) -> Self::Output {
        Module::forward(
            self,
            device,
            <Method<{ Context::Main }, { Transfer::Tdma }, { Quant::Inherit }>>::default(),
            state,
            input,
        )
    }
}
