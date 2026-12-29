//! [`Load`] implementations for diffusion, tensor-parallel, and convolution modules.

use std::marker::PhantomData;

use furiosa_opt_kernels::modules::convolution::{AntiAliased, Branch, Stack, Stage};
use furiosa_opt_kernels::modules::diffusion::{Adaptive, DropExtra};
use furiosa_opt_kernels::modules::parallel::{Exchanged, Gathered, RowParallel};
use furiosa_opt_kernels::ops::convolution::Convolution;
use furiosa_opt_kernels::ops::convolution::activation::Snake;
use furiosa_opt_kernels::ops::convolution::transpose::ConvolutionTranspose;
use furiosa_opt_kernels::tensor::parallel::Parallelism;
use furiosa_opt_std::prelude::{AxisName, M, bf16};

use crate::Error;
use crate::checkpoint::load::{RawReader, Target, load_raw_pair, mapped};
use crate::checkpoint::{Children, Load, Loader};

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

impl Load for DropExtra {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<L: Load, P: Parallelism> Load for RowParallel<L, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<L: Load, P: Parallelism, Strategy> Load for Gathered<L, P, Strategy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<L: Load, P: Parallelism> Load for Exchanged<L, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<First: Load, Norm: Load, Activation: Load, Second: Load> Load
    for Branch<First, Norm, Activation, Second>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Layers: Load, Resample: Load> Load for Stage<Layers, Resample> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<First: Load, Layer: Load, const REPEATS: usize> Load for Stack<First, Layer, REPEATS> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// AntiAliased

fn filter_bands<Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<bf16>, RawReader<bf16>), Error> {
    let mut children = Children::default();
    let shape = [1, 1, 12];
    let up = children.ask(loader.field("up", "upsample.filter", |l| l.floats(&shape)))?;
    let down =
        children.ask(loader.field("down", "downsample.lowpass.filter", |l| l.floats(&shape)))?;
    let (up, down) = children.node(up.zip(down))?;
    Ok((
        mapped(up, |taps: Vec<f32>| upsampling(&taps).repeat(Chips::SIZE)),
        mapped(down, |taps: Vec<f32>| lowpass(&taps).repeat(Chips::SIZE)),
    ))
}

/// The high (`split` 0) or the low half of `weight` in two BF16 values.
fn part(weight: f32, split: usize) -> bf16 {
    let high = bf16::from_f32(weight);
    [high, bf16::from_f32(weight - high.to_f32())][split]
}

fn upsampling(taps: &[f32]) -> Vec<bf16> {
    let mut band = Vec::with_capacity(512);
    for quad in 0..4 {
        for phase in 0..2 {
            for pair in 0..2 {
                for split in 0..2 {
                    for term in 0..2 {
                        for lag in 0..8 {
                            let m = (8 * term + lag) as isize - (4 * pair + quad) as isize;
                            let tap = 15 + phase as isize - 2 * m;
                            let weight = if (2..=8).contains(&m) && (0..12).contains(&tap) {
                                2.0 * taps[tap as usize]
                            } else {
                                0.0
                            };
                            band.push(part(weight, split));
                        }
                    }
                }
            }
        }
    }
    band
}

fn lowpass(taps: &[f32]) -> Vec<bf16> {
    let mut band = Vec::with_capacity(512);
    for lane in 0..8 {
        for split in 0..2 {
            for term in 0..2 {
                for reach in 0..16 {
                    let tap = (16 * term + reach) as isize - 2 * lane as isize;
                    let weight = if (0..12).contains(&tap) {
                        taps[tap as usize]
                    } else {
                        0.0
                    };
                    band.push(part(weight, split));
                }
            }
        }
    }
    band
}

impl<C: AxisName, Chips: M + 'static, U, D, I, F> Load for AntiAliased<C, Chips, U, D, I, F>
where
    (U, D): Target<(RawReader<bf16>, RawReader<bf16>)>,
    Snake<C, Chips, I, F>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let bands = children.ask(load_raw_pair(l, filter_bands::<Chips>))?;
            let snake = children.ask(l.field("snake", "act", Snake::<C, Chips, I, F>::load))?;
            let ((up, down), snake) = children.node(bands.zip(snake))?;
            Ok(Self {
                up: ConvolutionTranspose {
                    weight: up,
                    bias: (),
                    pads: PhantomData,
                },
                snake,
                down: Convolution {
                    weight: down,
                    bias: (),
                    pads: PhantomData,
                },
            })
        })
    }
}
