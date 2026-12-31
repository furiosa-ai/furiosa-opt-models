//! [`Load`] implementations for MiniMax H3 audio decoder and BigVGAN structs.

mod activation;
mod transpose;
mod waveform;

use crate::Error;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::Edge;
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::input::{
    BiasLayout, C1024, Folded, K7, Layout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::latent::{Latent, Lifted};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::{
    AmpBlock, AmpUnit, BigVGAN, C8, C16, C32, C64, C128, C256, C512, Stage, Stages,
};
use furiosa_opt_kernels::tensor::memory::{AutoLoad, Memory};
use furiosa_opt_std::prelude::*;

const PROJECTED: usize = 2048;

/// What the checkpoint names the children of each stage, which it counts across the chain.
const STAGES: [&[(&str, &str)]; 7] = [
    &[
        ("upsample", "ups.0.0"),
        ("narrow", "resblocks.0"),
        ("medium", "resblocks.1"),
        ("wide", "resblocks.2"),
    ],
    &[
        ("upsample", "ups.1.0"),
        ("narrow", "resblocks.3"),
        ("medium", "resblocks.4"),
        ("wide", "resblocks.5"),
    ],
    &[
        ("upsample", "ups.2.0"),
        ("narrow", "resblocks.6"),
        ("medium", "resblocks.7"),
        ("wide", "resblocks.8"),
    ],
    &[
        ("upsample", "ups.3.0"),
        ("narrow", "resblocks.9"),
        ("medium", "resblocks.10"),
        ("wide", "resblocks.11"),
    ],
    &[
        ("upsample", "ups.4.0"),
        ("narrow", "resblocks.12"),
        ("medium", "resblocks.13"),
        ("wide", "resblocks.14"),
    ],
    &[
        ("upsample", "ups.5.0"),
        ("narrow", "resblocks.15"),
        ("medium", "resblocks.16"),
        ("wide", "resblocks.17"),
    ],
    &[
        ("upsample", "ups.6.0"),
        ("narrow", "resblocks.18"),
        ("medium", "resblocks.19"),
        ("wide", "resblocks.20"),
    ],
];

impl<C: M + 'static, X: Memory> Load for Stages<C, X>
where
    Stage<C1024, C512, 5, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C512, C256, 5, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C256, C128, 2, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C128, C64, 2, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C64, C32, 2, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C32, C16, 2, C, X>: for<'a> AutoLoad<Loader<'a>>,
    Stage<C16, C8, 2, C, X, Edge>: for<'a> AutoLoad<Loader<'a>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let stages = (
                children.ask(l.field("stage0", "", |l| l.rename(STAGES[0], AutoLoad::build)))?,
                children.ask(l.field("stage1", "", |l| l.rename(STAGES[1], AutoLoad::build)))?,
                children.ask(l.field("stage2", "", |l| l.rename(STAGES[2], AutoLoad::build)))?,
                children.ask(l.field("stage3", "", |l| l.rename(STAGES[3], AutoLoad::build)))?,
                children.ask(l.field("stage4", "", |l| l.rename(STAGES[4], AutoLoad::build)))?,
                children.ask(l.field("stage5", "", |l| l.rename(STAGES[5], AutoLoad::build)))?,
                children.ask(l.field("stage6", "", |l| l.rename(STAGES[6], AutoLoad::build)))?,
            );
            children.node(match stages {
                (
                    Some(stage0),
                    Some(stage1),
                    Some(stage2),
                    Some(stage3),
                    Some(stage4),
                    Some(stage5),
                    Some(stage6),
                ) => Some(Self {
                    stage0,
                    stage1,
                    stage2,
                    stage3,
                    stage4,
                    stage5,
                    stage6,
                }),
                _ => None,
            })
        })
    }
}

// Folded

impl<C: M + 'static, T, B> Load for Folded<C, T, B>
where
    T: Target<Reader<HostTensor<bf16, m![{ C }, { Layout }]>>>,
    B: Target<Reader<HostTensor<f32, m![{ C }, { BiasLayout }]>>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                l.leaf(|l| {
                    let mut children = Children::default();
                    let projection =
                        children.ask(l.field("dec_in_proj.weight", "dec_in_proj.weight", |l| {
                            l.floats(&[PROJECTED, Latent::SIZE, 1])
                        }))?;
                    let bias =
                        children.ask(l.field("dec_in_proj.bias", "dec_in_proj.bias", |l| {
                            l.floats(&[PROJECTED])
                        }))?;
                    let pre =
                        children.ask(l.field("decoder.conv_pre", "decoder.conv_pre", |l| {
                            l.normed(&[C1024::SIZE, PROJECTED, K7::SIZE])
                        }))?;
                    let ((projection, bias), pre) = children.node(projection.zip(bias).zip(pre))?;
                    Ok(Reader::new(move || {
                        let (projection, bias, pre) =
                            (projection.read()?, bias.read()?, pre.read()?);
                        let mut lifted = vec![0.0_f64; PROJECTED * Lifted::SIZE];
                        for row in 0..PROJECTED {
                            let weights = &projection[row * Latent::SIZE..][..Latent::SIZE];
                            for channel in 0..Latent::SIZE {
                                lifted[row * Lifted::SIZE + channel] = f64::from(weights[channel]);
                            }
                            lifted[row * Lifted::SIZE + Latent::SIZE] = f64::from(bias[row]);
                        }
                        let mut folded = vec![0.0_f64; C1024::SIZE * K7::SIZE * Lifted::SIZE];
                        for out in 0..C1024::SIZE {
                            for tap in 0..K7::SIZE {
                                let to = &mut folded[(out * K7::SIZE + tap) * Lifted::SIZE..]
                                    [..Lifted::SIZE];
                                for middle in 0..PROJECTED {
                                    let weight = pre[(out * PROJECTED + middle) * K7::SIZE + tap];
                                    for (sum, &value) in to[..=Latent::SIZE]
                                        .iter_mut()
                                        .zip(&lifted[middle * Lifted::SIZE..][..=Latent::SIZE])
                                    {
                                        *sum += weight * value;
                                    }
                                }
                            }
                        }
                        let coefficients = folded.iter().map(|&value| bf16::from_f32(value as f32));
                        let coefficients: Vec<bf16> = coefficients.collect();
                        Ok(HostTensor::from_vec(coefficients.repeat(C::SIZE)))
                    }))
                })
            }))?;
            let bias = children.ask(l.field("bias", "decoder.conv_pre.bias", |l| {
                l.leaf(|l| Ok(l.floats(&[C1024::SIZE])?.replicated::<C, _>()))
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

impl<Normalization: Load, Convolution: Load, Stages: Load, Waveform: Load> Load
    for BigVGAN<Normalization, Convolution, Stages, Waveform>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.rename(
            &[("stages", "decoder"), ("waveform", "decoder")],
            Self::build,
        )
    }
}

fn unit<Activation: Load, Dilated: Load, Undilated: Load, Add: Load>(
    loader: &mut Loader<'_>,
    index: usize,
) -> Result<AmpUnit<Activation, Dilated, Undilated, Add>, Error> {
    let activation = |at: usize| format!("activations.{}", 2 * index + at);
    let mut children = Children::default();
    let first = children.ask(loader.field("activation", &activation(0), Activation::load))?;
    let dilated = &format!("convs1.{index}");
    let dilated = children.ask(loader.field("dilated", dilated, Dilated::load))?;
    let next = children.ask(loader.field("next", &activation(1), Activation::load))?;
    let undilated = &format!("convs2.{index}");
    let undilated = children.ask(loader.field("undilated", undilated, Undilated::load))?;
    let add = children.ask(loader.field("add", "", Add::load))?;
    children
        .node(first.zip(dilated).zip(next.zip(undilated)).zip(add))
        .map(
            |(((activation, dilated), (next, undilated)), add)| AmpUnit {
                activation,
                dilated,
                next,
                undilated,
                add,
            },
        )
}

impl<Activation: Load, First: Load, Second: Load, Third: Load, Undilated: Load, Add: Load> Load
    for AmpBlock<Activation, First, Second, Third, Undilated, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "", |l| unit(l, 0)))?;
            let second = children.ask(l.field("second", "", |l| unit(l, 1)))?;
            let third = children.ask(l.field("third", "", |l| unit(l, 2)))?;
            children
                .node(first.zip(second).zip(third))
                .map(|((first, second), third)| Self {
                    first,
                    second,
                    third,
                })
        })
    }
}
