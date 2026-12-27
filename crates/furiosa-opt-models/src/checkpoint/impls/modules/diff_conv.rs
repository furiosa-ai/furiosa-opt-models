//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! diffusion, tensor-parallel, and convolution modules.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::modules::convolution::{
    AntiAliased, Branch, ConvNext, Normalized, Scale, Stack, Stage,
};
use furiosa_opt_kernels::modules::diffusion::{Adaptive, DropExtra, Head, PairedHead};
use furiosa_opt_kernels::modules::parallel::{Exchanged, Gathered, RowParallel};
use furiosa_opt_kernels::ops::functional::convolution::Convolution;
use furiosa_opt_kernels::ops::functional::convolution::activation::Snake;
use furiosa_opt_kernels::ops::functional::convolution::transpose::ConvolutionTranspose;
use furiosa_opt_kernels::tensor::parallel::Parallelism;
use furiosa_opt_std::prelude::{AxisName, M, bf16};

use super::super::{RawReader, Target, load_raw_pair};
use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

parameters! {
    Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm> {
        modulation: Modulation = "",
        attention: Attention = "",
        feedforward: FeedForward = "",
        norm: Norm = "",
        feedforward_norm: FeedForwardNorm = "",
        gate: Gate = "",
    }
}

parameters! {
    Head<Modulation, Norm, Projection> {
        modulation: Modulation = "",
        norm: Norm = "",
        projection: Projection = "",
    }
}

parameters! {
    PairedHead<Video, Audio> { video: Video = "", audio: Audio = "" }
}

parameters! {
    DropExtra => Self,
}

parameters! {
    [L; P: Parallelism] RowParallel<L, P>;
    In<X> = RowParallel<L::In<X>, P>;
    RowParallel::new { operation: L = "" }
}

parameters! {
    [L; P: Parallelism, Strategy] Gathered<L, P, Strategy>;
    In<X> = Gathered<L::In<X>, P, Strategy>;
    Gathered::new { operation: L = "" }
}

parameters! {
    [L; P: Parallelism] Exchanged<L, P>;
    In<X> = Exchanged<L::In<X>, P>;
    Exchanged::new { operation: L = "" }
}

parameters! {
    Normalized<Norm, Activation, Conv> {
        norm: Norm = "",
        activation: Activation = "",
        convolution: Conv = "",
    }
}

parameters! {
    Branch<First, Norm, Activation, Second> {
        first: First = "",
        norm: Norm = "",
        activation: Activation = "",
        second: Second = "",
    }
}

parameters! {
    Scale<Downsample, Inner, Upsample> {
        downsample: Downsample = "",
        inner: Inner = "",
        upsample: Upsample = "",
    }
}

parameters! {
    Stage<Layers, Resample> { layers: Layers = "", resample: Resample = "" }
}

parameters! {
    ConvNext<Conv, Norm, FeedForward, Add> {
        convolution: Conv = "",
        norm: Norm = "",
        feedforward: FeedForward = "",
        add: Add = "",
    }
}

parameters! {
    [First, Layer; const REPEATS: usize] Stack<First, Layer, REPEATS>;
    In<X> = Stack<First::In<X>, Layer::In<X>, REPEATS>;
    { first: First = "", layers: [Layer; REPEATS] = "" }
}

// AntiAliased

fn filter_bands<X: M>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<bf16>, RawReader<bf16>), Error> {
    let taps = |l: &mut Loader<'_>| -> Result<[f32; 12], Error> {
        let taps = l.floats(&[1, 1, 12])?;
        Ok(taps.try_into().expect("twelve taps, the shape checked"))
    };
    let mut children = Children::default();
    let up = children.ask(loader.field("up", "upsample.filter", taps))?;
    let down = children.ask(loader.field("down", "downsample.lowpass.filter", taps))?;
    let (up, down) = children.node(up.zip(down))?;
    let part = |weight: f32, split: usize| {
        let high = bf16::from_f32(weight);
        [high, bf16::from_f32(weight - high.to_f32())][split]
    };
    let mut upsampling = Vec::with_capacity(512);
    for quad in 0..4 {
        for phase in 0..2 {
            for pair in 0..2 {
                for split in 0..2 {
                    for term in 0..2 {
                        for lag in 0..8 {
                            let m = (8 * term + lag) as isize - (4 * pair + quad) as isize;
                            let tap = 15 + phase as isize - 2 * m;
                            let weight = if (2..=8).contains(&m) && (0..12).contains(&tap) {
                                2.0 * up[tap as usize]
                            } else {
                                0.0
                            };
                            upsampling.push(part(weight, split));
                        }
                    }
                }
            }
        }
    }
    let mut lowpass = Vec::with_capacity(512);
    for lane in 0..8 {
        for split in 0..2 {
            for term in 0..2 {
                for reach in 0..16 {
                    let tap = (16 * term + reach) as isize - 2 * lane as isize;
                    let weight = if (0..12).contains(&tap) {
                        down[tap as usize]
                    } else {
                        0.0
                    };
                    lowpass.push(part(weight, split));
                }
            }
        }
    }
    let upsampling = upsampling.repeat(X::SIZE);
    let lowpass = lowpass.repeat(X::SIZE);
    Ok((
        Arc::new(move || Ok(upsampling.clone())),
        Arc::new(move || Ok(lowpass.clone())),
    ))
}

impl<C: AxisName, X: M + 'static, U, D, I, F> Load for AntiAliased<C, X, U, D, I, F>
where
    (U, D): Target<(RawReader<bf16>, RawReader<bf16>)>,
    Snake<C, X, I, F>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let bands = children.ask(load_raw_pair(l, filter_bands::<X>))?;
            let snake = children.ask(l.field("snake", "act", Snake::<C, X, I, F>::load))?;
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

leaves! {
    [U, D, I, F; C: AxisName, X: M] AntiAliased<C, X, U, D, I, F>;
    In<T> = AntiAliased<C, X, U::In<T>, D::In<T>, I::In<T>, F::In<T>>;
    {
        up: ConvolutionTranspose<U, (), 2>,
        snake: Snake<C, X, I, F>,
        down: Convolution<D, (), 2>,
    }
}
