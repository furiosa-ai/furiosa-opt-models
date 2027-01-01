//! [`Load`] implementations for normalizations.

use crate::Error;
use crate::checkpoint::transfer::Source;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::normalization::head::{HeadNorm, Replicated};
use furiosa_opt_kernels::modules::normalization::{LayerNorm, RmsNorm};
use furiosa_opt_kernels::modules::rotary::Rotary;
use furiosa_opt_kernels::tensor::scalar::F32;
use furiosa_opt_kernels::tensor::{Ones, Parameter};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

// RmsNorm

impl<Width: AxisName, const EPSILON: usize, Chips: M, P: Load> Load
    for RmsNorm<Width, F32<EPSILON>, Chips, P>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(&[], Self::build)
    }
}

impl<S: M + 'static, Chips: M + 'static, C: M + 'static, E: M + 'static> Load
    for Ones<Parameter<S, Chips, Source<bf16, C, E>>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader
            .constant(|_| {
                let ones = vec![bf16::from_f32(1.0); Chips::SIZE * S::SIZE];
                Ok(Reader::ready(ones).host::<m![{ Chips }, { S }]>())
            })
            .map(|ones| Self(Parameter::new(ones)))
    }
}

// LayerNorm

impl<W: Load, C: M + 'static, E: M + 'static, const EPSILON: usize> Load
    for LayerNorm<W, Source<f32, C, E>, EPSILON>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", W::load))?;
            let bias = children.ask(l.field("bias", W::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            let epsilon = l.field("epsilon", |l| {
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

impl<Head: AxisName, Chips: M + 'static, G, E, const EPSILON: usize, Rotated: AxisName> Load
    for HeadNorm<Head, Chips, Source<f32, Chips, G>, Source<f32, Chips, E>, EPSILON, Rotated>
where
    G: M + 'static,
    E: M + 'static,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", |l| {
                l.leaf(|l| {
                    let gain = gain::<Head, Rotated>(l)?;
                    Ok(gain.replicated::<Chips, m![{ Chips }, { m![Head] }]>())
                })
            })?;
            let epsilon = l.field("epsilon", |l| {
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

/// The gain in BF16, repeated for the heads that one pass norms, and an epsilon the kernel compiles.
impl<Head, Chips, H, G, const BITS: usize, const EPSILON: usize, Rotated> Load
    for HeadNorm<
        Head,
        Chips,
        Parameter<Replicated<Head>, H, Source<bf16, Chips, G>>,
        F32<BITS>,
        EPSILON,
        Rotated,
    >
where
    Head: AxisName,
    Chips: M + 'static,
    H: M,
    G: M + 'static,
    Rotated: AxisName,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", |l| {
                l.leaf(|l| {
                    let heads = gain::<Head, Rotated>(l)?.map(|gain| {
                        let gain = gain.into_iter().map(bf16::from_f32).collect::<Vec<_>>();
                        let heads = <Replicated<Head> as M>::SIZE;
                        gain.into_iter().cycle().take(heads).collect::<Vec<_>>()
                    });
                    Ok(heads.replicated::<Chips, m![{ Chips }, { Replicated<Head> }]>())
                })
            })?;
            Ok(Self {
                weight: Parameter::new(weight),
                epsilon: F32,
                head: PhantomData,
            })
        })
    }
}

/// The gain of each feature of a head, in the order that `Rotated` pairs them.
fn gain<Head: AxisName, Rotated: AxisName>(
    loader: &mut Loader<'_>,
) -> Result<Reader<Vec<f32>>, Error> {
    Ok(loader.floats(&[Head::SIZE])?.map(|values| {
        let mut ordered = vec![0.0_f32; Head::SIZE];
        for (dim, value) in values.into_iter().enumerate() {
            ordered[Rotary::<Head, Rotated>::paired(dim)] = value;
        }
        ordered
    }))
}
