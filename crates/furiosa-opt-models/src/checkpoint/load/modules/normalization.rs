//! [`Load`] implementations for normalizations.

use crate::Error;
use crate::checkpoint::load::{HostReader, Layers, Target};
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::kernels::attention::full::head;
use furiosa_opt_kernels::modules::normalization::head::HeadNorm;
use furiosa_opt_kernels::modules::normalization::{LayerNorm, RmsNorm, UnitRmsNorm};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_kernels::tensor::Parameter;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

// UnitRmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M + 'static, T> Load
    for UnitRmsNorm<Width, EPSILON, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { m![Width] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            l.field("weight", "weight", |l| {
                l.constant(|_| {
                    let ones = vec![bf16::from_f32(1.0); Chips::SIZE * Width::SIZE];
                    Ok(Reader::ready(ones).host::<m![{ Chips }, { m![Width] }]>())
                })
            })
            .map(|ones| Self(RmsNorm::new(ones)))
        })
    }
}

// LayerNorm

impl<W: Load, Epsilon, const EPSILON: usize> Load for LayerNorm<W, Epsilon, EPSILON>
where
    Epsilon: Target<HostReader<f32, m![{ m![1] }, { m![1] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "weight", W::load))?;
            let bias = children.ask(l.field("bias", "bias", W::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                l.constant(|_| {
                    Ok(Reader::ready(vec![f32::from_bits(EPSILON as u32)])
                        .host::<m![{ m![1] }, { m![1] }]>())
                })
            })?;
            Ok(Self::new(weight, bias, epsilon))
        })
    }
}

// HeadNorm

fn replicate_gain<Head: AxisName, Chips: M>(
    gain: HostTensor<f32, m![{ Chips }, { m![Head] }]>,
) -> HostTensor<bf16, m![{ Chips }, { head::Replicated<Head> }]> {
    let replicated = gain
        .into_vec()
        .chunks(Head::SIZE)
        .flat_map(|head| {
            head.iter()
                .map(|&value| bf16::from_f32(value))
                .cycle()
                .take(<head::Replicated<Head> as M>::SIZE)
        })
        .collect::<Vec<_>>();
    HostTensor::from_vec(replicated)
}

impl<Head: AxisName, Chips: M + 'static, T> Target<HostReader<f32, m![{ Chips }, { m![Head] }]>>
    for Parameter<head::Replicated<Head>, Chips, T>
where
    T: Target<HostReader<bf16, m![{ Chips }, { head::Replicated<Head> }]>>,
{
    fn depth() -> Option<usize> {
        T::depth()
    }

    fn fill(layers: Layers<HostReader<f32, m![{ Chips }, { m![Head] }]>>) -> Self {
        let gains = layers.map(|gain| gain.map(replicate_gain::<Head, Chips>));
        Self::new(T::fill(gains))
    }
}

fn head_gain<Head: AxisName, Rotated: AxisName, Chips: M>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ Chips }, { m![Head] }]>, Error> {
    Ok(loader.floats(&[Head::SIZE])?.map(|values| {
        let mut ordered = vec![0.0_f32; Head::SIZE];
        for (dim, value) in values.into_iter().enumerate() {
            ordered[Rotary::<Head, Rotated>::paired(dim)] = value;
        }
        HostTensor::from_vec(ordered.repeat(Chips::SIZE))
    }))
}

impl<Head: AxisName, Chips: M + 'static, P, Epsilon, const EPSILON: usize, Rotated: AxisName> Load
    for HeadNorm<Head, Chips, P, Epsilon, EPSILON, Rotated>
where
    P: Target<HostReader<f32, m![{ Chips }, { m![Head] }]>>,
    Epsilon: Target<HostReader<f32, m![{ Chips }, { m![1] }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "weight", |l| {
                l.leaf(head_gain::<Head, Rotated, Chips>)
            })?;
            let epsilon = l.field("epsilon", "epsilon", |l| {
                l.constant(|_| {
                    let values = vec![f32::from_bits(EPSILON as u32); Chips::SIZE];
                    Ok(Reader::ready(values).host::<m![{ Chips }, { m![1] }]>())
                })
            })?;
            Ok(Self {
                weight,
                epsilon,
                head: PhantomData,
            })
        })
    }
}
