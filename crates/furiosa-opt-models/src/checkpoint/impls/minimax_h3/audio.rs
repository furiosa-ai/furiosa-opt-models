//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! MiniMax H3 audio decoder and BigVGAN structs.

use std::sync::Arc;

use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::input::{
    BiasLayout, C1024, Folded, K7, Layout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::{StageChain, WaveformHead};
use furiosa_opt_kernels::modules::audio::{AmpBlock, AmpUnit, BigVGAN, BigVganStage};
use furiosa_opt_kernels::ops::functional::convolution::Coefficients;
use furiosa_opt_kernels::ops::functional::convolution::input::{Latent, Lifted};
use furiosa_opt_std::prelude::*;

use super::super::{HostReader, Target, load_host, normed, replicated};
use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

const PROJECTED: usize = 2048;

/// A stage of the chain, whose checkpoint names count it and its children across the chain.
trait Indexed: Sized {
    fn load(loader: &mut Loader<'_>, stage: usize) -> Result<Self, Error>;
}

impl<Upsample: Load, Narrow: Load, Medium: Load, Wide: Load, Average: Load> Indexed
    for BigVganStage<Upsample, Narrow, Medium, Wide, Average>
{
    fn load(loader: &mut Loader<'_>, stage: usize) -> Result<Self, Error> {
        loader.field(&format!("stage{stage}"), "", |l| {
            let block = |kernel: usize| format!("resblocks.{}", 3 * stage + kernel);
            let mut children = Children::default();
            let upsample =
                children.ask(l.field("upsample", &format!("ups.{stage}.0"), Upsample::load))?;
            let narrow = children.ask(l.field("narrow", &block(0), Narrow::load))?;
            let medium = children.ask(l.field("medium", &block(1), Medium::load))?;
            let wide = children.ask(l.field("wide", &block(2), Wide::load))?;
            let average = children.ask(l.field("average", "", Average::load))?;
            let blocks = narrow.zip(medium).zip(wide);
            children.node(upsample.zip(blocks).zip(average)).map(
                |((upsample, ((narrow, medium), wide)), average)| Self {
                    upsample,
                    narrow,
                    medium,
                    wide,
                    average,
                },
            )
        })
    }
}

impl<S0, S1, S2, S3, S4, S5, S6> Load for StageChain<S0, S1, S2, S3, S4, S5, S6>
where
    S0: Indexed,
    S1: Indexed,
    S2: Indexed,
    S3: Indexed,
    S4: Indexed,
    S5: Indexed,
    S6: Indexed,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let stages = (
                children.ask(S0::load(l, 0))?,
                children.ask(S1::load(l, 1))?,
                children.ask(S2::load(l, 2))?,
                children.ask(S3::load(l, 3))?,
                children.ask(S4::load(l, 4))?,
                children.ask(S5::load(l, 5))?,
                children.ask(S6::load(l, 6))?,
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

leaves! {
    StageChain<S0, S1, S2, S3, S4, S5, S6> {
        stage0: S0,
        stage1: S1,
        stage2: S2,
        stage3: S3,
        stage4: S4,
        stage5: S5,
        stage6: S6,
    }
}

parameters! {
    WaveformHead<Activation, Waveform> { activation_post: Activation, conv_post: Waveform }
}

// Folded

impl<C: M + 'static, T, B> Load for Folded<C, T, B>
where
    T: Target<HostReader<bf16, m![{ C }, { Layout }]>>,
    B: Target<HostReader<f32, m![{ C }, { BiasLayout }]>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight =
                children.ask(l.field("weight", "", |l| load_host(l, folded_coefficients::<C>)))?;
            let bias = children.ask(l.field("bias", "decoder.conv_pre.bias", |l| {
                load_host(l, folded_bias::<C>)
            }))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self { weight, bias })
        })
    }
}

leaves! {
    [T, B; C: M] Folded<C, T, B>;
    In<Space> = Folded<C, T::In<Space>, B::In<Space>>;
    { weight: Coefficients<Lifted, C1024, K7, C, T>, bias: B }
}

fn folded_coefficients<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<bf16, m![{ C }, { Layout }]>, Error> {
    let mut children = Children::default();
    let projection = children.ask(loader.field(
        "dec_in_proj.weight",
        "dec_in_proj.weight",
        |l| l.floats(&[PROJECTED, Latent::SIZE, 1]),
    ))?;
    let bias = children.ask(loader.field("dec_in_proj.bias", "dec_in_proj.bias", |l| {
        l.floats(&[PROJECTED])
    }))?;
    let pre = children.ask(loader.field("decoder.conv_pre", "decoder.conv_pre", |l| {
        normed(l, &[C1024::SIZE, PROJECTED, K7::SIZE])
    }))?;
    let ((projection, bias), pre) = children.node(projection.zip(bias).zip(pre))?;
    Ok(Arc::new(move || {
        let fold = Fold {
            projection: projection()?,
            bias: bias()?,
        };
        let folded = fold.apply(pre()?);
        let coefficients: Vec<bf16> = folded.into_iter().map(bf16::from_f32).collect();
        Ok(HostTensor::from_vec(coefficients.repeat(C::SIZE)))
    }))
}

fn folded_bias<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { BiasLayout }]>, Error> {
    loader.floats(&[C1024::SIZE]).map(replicated::<C, _, _>)
}

struct Fold {
    projection: Vec<f32>,
    bias: Vec<f32>,
}

impl Fold {
    fn apply(&self, pre: Vec<f64>) -> Vec<f32> {
        let mut lifted = vec![0.0_f64; PROJECTED * Lifted::SIZE];
        for row in 0..PROJECTED {
            let weights = &self.projection[row * Latent::SIZE..][..Latent::SIZE];
            for channel in 0..Latent::SIZE {
                lifted[row * Lifted::SIZE + channel] = f64::from(weights[channel]);
            }
            lifted[row * Lifted::SIZE + Latent::SIZE] = f64::from(self.bias[row]);
        }
        let mut folded = vec![0.0_f64; C1024::SIZE * K7::SIZE * Lifted::SIZE];
        for out in 0..C1024::SIZE {
            for tap in 0..K7::SIZE {
                let to = &mut folded[(out * K7::SIZE + tap) * Lifted::SIZE..][..Lifted::SIZE];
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
        folded.iter().map(|&value| value as f32).collect()
    }
}

parameters! {
    BigVGAN<Normalization, Convolution, Stages, Waveform> {
        normalization: Normalization = "",
        convolution: Convolution = "",
        stages: Stages = "decoder",
        waveform: Waveform = "decoder",
    }
}

leaves! {
    BigVganStage<Upsample, Narrow, Medium, Wide, Average> {
        upsample: Upsample,
        narrow: Narrow,
        medium: Medium,
        wide: Wide,
        average: Average,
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

leaves! {
    AmpBlock<Activation, First, Second, Third, Undilated, Add> {
        first: AmpUnit<Activation, First, Undilated, Add>,
        second: AmpUnit<Activation, Second, Undilated, Add>,
        third: AmpUnit<Activation, Third, Undilated, Add>,
    }
}

leaves! {
    AmpUnit<Activation, Dilated, Undilated, Add> {
        activation: Activation,
        dilated: Dilated,
        next: Activation,
        undilated: Undilated,
        add: Add,
    }
}
