//! [`Load`] of the projections whose FP32 coefficients the kernels hold as two BF16 parts.

use crate::Error;
use crate::checkpoint::codec::split;
use crate::checkpoint::load::{HostReader, RawReader, Target};
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::split::{
    Embedding, Frequency, Precise, Sides, Stacked, TimeEmbedding,
};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

fn read_stored<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<f32>, RawReader<f32>), Error> {
    let mut children = Children::default();
    let weight =
        children.ask(loader.field("weight", "weight", |l| l.floats(&[Out::SIZE, In::SIZE])))?;
    let bias = children.ask(loader.field("bias", "bias", |l| l.floats(&[Out::SIZE])))?;
    children.node(weight.zip(bias))
}

fn embedding_pair<In: AxisName, Out: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    ),
    Error,
> {
    let (weight, bias) = read_stored::<In, Out>(loader)?;
    let coefficients = weight.map(|weight| {
        let (high, low) = weight
            .into_iter()
            .map(split)
            .unzip::<_, _, Vec<_>, Vec<_>>();
        let (inputs, outputs) = (In::SIZE, Out::SIZE);
        let mut coefficients = vec![bf16::from_f32(0.0); 2 * outputs * 2 * inputs];
        for (o, row) in high.chunks_exact(inputs).enumerate() {
            let dst = &mut coefficients[o * 2 * inputs..][..2 * inputs];
            dst[..inputs].copy_from_slice(row);
            dst[inputs..].copy_from_slice(row);
        }
        for (o, row) in low.chunks_exact(inputs).enumerate() {
            coefficients[(outputs + o) * 2 * inputs..][..inputs].copy_from_slice(row);
        }
        coefficients
    });
    Ok((coefficients.host(), bias.host()))
}

// Precise

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Matrix, Offset> Load
    for Precise<In, Out, Chips, Matrix, Offset>
where
    (Matrix, Offset): Target<(
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, In]>,
        HostReader<f32, m![Out]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = loader.leaf(|l| {
            let (weight, bias) = read_stored::<In, Out>(l)?;
            let stacked = weight.map(|weight| {
                let (high, low) = weight
                    .into_iter()
                    .map(split)
                    .unzip::<_, _, Vec<_>, Vec<_>>();
                [high, low].concat()
            });
            Ok((
                stacked.host::<m![{ Symbol<Stacked<Out>> }, In]>(),
                bias.host::<m![Out]>(),
            ))
        })?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

// Embedding

impl<In: AxisName, Out: AxisName, Chips: M + 'static, Matrix, Offset> Load
    for Embedding<In, Out, Chips, Matrix, Offset>
where
    (Matrix, Offset): Target<(
        HostReader<bf16, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
        HostReader<f32, m![Out]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let (weight, bias) = loader.leaf(embedding_pair::<In, Out>)?;
        Ok(Self {
            weight,
            bias,
            shape: PhantomData,
        })
    }
}

// TimeEmbedding

impl<Hidden: AxisName, Out: AxisName, Chips: M + 'static, First, Second, Frequencies> Load
    for TimeEmbedding<Hidden, Out, Chips, First, Second, Frequencies>
where
    First: Load,
    Second: Load,
    Frequencies: Target<HostReader<f32, m![Frequency]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "proj_in", First::load))?;
            let second = children.ask(l.field("second", "proj_out", Second::load))?;
            let (first, second) = children.node(first.zip(second))?;
            let frequencies = l.field("frequencies", "frequencies", |l| {
                l.constant(|_| {
                    let values: Vec<f32> = (0..Frequency::SIZE)
                        .map(|j| (-(10000f32.ln()) * j as f32 / Frequency::SIZE as f32).exp())
                        .collect();
                    Ok(Reader::ready(values).host::<m![Frequency]>())
                })
            })?;
            Ok(Self {
                frequencies,
                first,
                second,
                shape: PhantomData,
            })
        })
    }
}
