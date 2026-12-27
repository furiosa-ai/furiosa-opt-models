//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! MiniMax H3 audio decoder and BigVGAN structs.

use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::input::{
    BiasLayout, C1024, Folded, K7, Layout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::{StageChain, WaveformHead};
use furiosa_opt_kernels::models::diffusion::{AmpBlock, AmpUnit, BigVGAN, BigVganStage};
use furiosa_opt_kernels::modules::generic::Named;
use furiosa_opt_kernels::ops::functional::convolution::Coefficients;
use furiosa_opt_kernels::ops::functional::convolution::input::{Latent, Lifted};
use furiosa_opt_std::prelude::*;

use super::super::{HostReader, Target, load_host, ready_vec};
use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

const PROJECTED: usize = 2048;

parameters! {
    StageChain<S0, S1, S2, S3, S4, S5, S6> {
        stage0: S0 = "",
        stage1: S1 = "",
        stage2: S2 = "",
        stage3: S3 = "",
        stage4: S4 = "",
        stage5: S5 = "",
        stage6: S6 = "",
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
    In<X> = Folded<C, T::In<X>, B::In<X>>;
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
    let folded = Fold { projection, bias }.apply(pre);
    let coefficients: Vec<bf16> = folded.into_iter().map(bf16::from_f32).collect();
    Ok(ready_vec(coefficients.repeat(C::SIZE)))
}

fn folded_bias<C: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<HostReader<f32, m![{ C }, { BiasLayout }]>, Error> {
    let bias = loader.floats(&[C1024::SIZE])?;
    Ok(ready_vec(bias.repeat(C::SIZE)))
}

fn normed(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Vec<f64>, Error> {
    let rows = shape[0];
    let mut children = Children::default();
    let magnitude =
        children.ask(loader.field("weight_g", "weight_g", |l| l.floats(&[rows, 1, 1])))?;
    let direction = children.ask(loader.field("weight_v", "weight_v", |l| l.floats(shape)))?;
    let (magnitude, direction) = children.node(magnitude.zip(direction))?;
    let row = direction.len() / rows;
    let normed = direction
        .chunks_exact(row)
        .zip(magnitude)
        .flat_map(|(row, g)| {
            let norm = row
                .iter()
                .map(|&v| f64::from(v).powi(2))
                .sum::<f64>()
                .sqrt();
            row.iter().map(move |&v| f64::from(g) * f64::from(v) / norm)
        });
    Ok(normed.collect())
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
        stages: Stages = "",
        waveform: Waveform = "",
    }
}

parameters! {
    BigVganStage<Upsample, Narrow, Medium, Wide, Average> {
        upsample: Upsample = "",
        narrow: Narrow = "",
        medium: Medium = "",
        wide: Wide = "",
        average: Average = "",
    }
}

parameters! {
    AmpBlock<Activation, First, Second, Third, Undilated, Add> {
        first: AmpUnit<
            Named<"activations.0", Activation>,
            Named<"convs1.0", First>,
            Named<"activations.1", Activation>,
            Named<"convs2.0", Undilated>,
            Add,
        > = "",
        second: AmpUnit<
            Named<"activations.2", Activation>,
            Named<"convs1.1", Second>,
            Named<"activations.3", Activation>,
            Named<"convs2.1", Undilated>,
            Add,
        > = "",
        third: AmpUnit<
            Named<"activations.4", Activation>,
            Named<"convs1.2", Third>,
            Named<"activations.5", Activation>,
            Named<"convs2.2", Undilated>,
            Add,
        > = "",
    }
}

parameters! {
    AmpUnit<Activation, Dilated, Next, Undilated, Add> {
        activation: Activation = "",
        dilated: Dilated = "",
        next: Next = "",
        undilated: Undilated = "",
        add: Add = "",
    }
}
