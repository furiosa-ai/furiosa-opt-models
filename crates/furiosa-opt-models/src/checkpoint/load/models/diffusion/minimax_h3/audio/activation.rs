//! [`Load`] of the anti-aliased periodic activation: its fixed-point periods and its filter bands.

use crate::Error;
use crate::checkpoint::codec::split;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::snake::{AntiAliased, Snake};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::transpose::ConvolutionTranspose;
use furiosa_opt_kernels::modules::convolution::Convolution;
use furiosa_opt_std::prelude::*;
use std::f64::consts::PI;
use std::marker::PhantomData;

impl<C: AxisName, Chips: M + 'static, I, F> Load for Snake<C, Chips, I, F>
where
    (I, I, F): Target<(
        Reader<HostTensor<i32, m![{ Chips }, { m![C] }]>>,
        Reader<HostTensor<i32, m![{ Chips }, { m![C] }]>>,
        Reader<HostTensor<f32, m![{ Chips }, { m![C] }]>>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (periods, offset, weight) = l.leaf(|l| {
                let mut children = Children::default();
                let alpha = children.ask(l.field("alpha", "alpha", |l| l.floats(&[C::SIZE])))?;
                let beta = children.ask(l.field("beta", "beta", |l| l.floats(&[C::SIZE])))?;
                let (alpha, beta) = children.node(alpha.zip(beta))?;
                fn fixed(value: f64, bits: i32) -> i32 {
                    (value * 2f64.powi(bits)).round_ties_even() as i32
                }
                fn scale(beta: f32) -> f64 {
                    0.5 / (f64::from(beta).exp() + 1e-9)
                }
                let periods = alpha.map(|alpha| -> Vec<i32> {
                    let period = |a: f32| fixed(f64::from(a).exp() / PI, 30);
                    alpha.into_iter().map(period).collect()
                });
                let offset = beta.clone().map(|beta| {
                    beta.into_iter()
                        .map(|b| fixed(scale(b), 21))
                        .collect::<Vec<_>>()
                });
                let weight = beta.map(|beta| {
                    beta.into_iter()
                        .map(|b| -scale(b) as f32)
                        .collect::<Vec<_>>()
                });
                Ok((
                    periods.replicated::<Chips, _>(),
                    offset.replicated::<Chips, _>(),
                    weight.replicated::<Chips, _>(),
                ))
            })?;
            Ok(Self {
                periods,
                offset,
                weight,
                shape: PhantomData,
            })
        })
    }
}

impl<C: AxisName, Chips: M + 'static, U, D, I, F> Load for AntiAliased<C, Chips, U, D, I, F>
where
    (U, D): Target<(Reader<Vec<bf16>>, Reader<Vec<bf16>>)>,
    Snake<C, Chips, I, F>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let bands = children.ask(l.leaf(|l| {
                let mut children = Children::default();
                let shape = [1, 1, 12];
                let up = children.ask(l.field("up", "upsample.filter", |l| l.floats(&shape)))?;
                let down = children
                    .ask(l.field("down", "downsample.lowpass.filter", |l| l.floats(&shape)))?;
                let (up, down) = children.node(up.zip(down))?;
                Ok((
                    up.map(|taps| {
                        let mut band = Vec::with_capacity(512);
                        for quad in 0..4 {
                            for phase in 0..2 {
                                for pair in 0..2 {
                                    for part in 0..2 {
                                        for term in 0..2 {
                                            for lag in 0..8 {
                                                let m = (8 * term + lag) as isize
                                                    - (4 * pair + quad) as isize;
                                                let tap = 15 + phase as isize - 2 * m;
                                                let weight = if (2..=8).contains(&m)
                                                    && (0..12).contains(&tap)
                                                {
                                                    2.0 * taps[tap as usize]
                                                } else {
                                                    0.0
                                                };
                                                band.push(<[bf16; 2]>::from(split(weight))[part]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        band.repeat(Chips::SIZE)
                    }),
                    down.map(|taps| {
                        let mut band = Vec::with_capacity(512);
                        for lane in 0..8 {
                            for part in 0..2 {
                                for term in 0..2 {
                                    for reach in 0..16 {
                                        let tap = (16 * term + reach) as isize - 2 * lane as isize;
                                        let weight = if (0..12).contains(&tap) {
                                            taps[tap as usize]
                                        } else {
                                            0.0
                                        };
                                        band.push(<[bf16; 2]>::from(split(weight))[part]);
                                    }
                                }
                            }
                        }
                        band.repeat(Chips::SIZE)
                    }),
                ))
            }))?;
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
