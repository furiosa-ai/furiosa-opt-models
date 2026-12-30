//! [`Load`] implementations for the modulated layers of diffusion transformers.

use crate::Error;
use crate::checkpoint::load::{HostReader, Target, padded};
use crate::checkpoint::{Children, Load, Loader};
use furiosa_opt_kernels::kernels::linear::modulation::ShiftScale;
use furiosa_opt_kernels::modules::diffusion::{Adaptive, HeadModulation};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl<
    Modulation: Load,
    Attention: Load,
    FeedForward: Load,
    Norm: Load,
    Gate: Load,
    FeedForwardNorm: Load,
> Load for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[
                ("modulation", "adaln_proj.linear"),
                ("attention", "attn"),
                ("feedforward", "mlp"),
                ("norm", "norm1"),
                ("feedforward_norm", "norm2"),
            ],
            Self::build,
        )
    }
}

fn offsets<R: AxisName, C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { m![{ Symbol<R> }, 1 # 8] }]>, Error> {
    let bias = loader.floats(&[R::SIZE])?;
    Ok(bias.map(padded::<8>).replicated::<C, _>())
}

impl<In: AxisName, W: AxisName, const TIMESTEP: usize, Chips: M + 'static, T, B> Load
    for HeadModulation<In, W, TIMESTEP, Chips, T, B>
where
    T: Load,
    B: Target<HostReader<f32, m![{ Chips }, { m![{ Symbol<ShiftScale<W>> }, 1 # 8] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", T::load))?;
            let bias = children
                .ask(l.field("bias", "bias", |l| l.leaf(offsets::<ShiftScale<W>, Chips>)))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                shape: PhantomData,
            })
        })
    }
}
