//! [`Load`] implementations for the audio decoder and its BigVGAN.

use crate::Error;
use crate::checkpoint::codec::split;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio_vae::input::{
    BiasLayout, C1024, Folded, K7, Layout,
};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio_vae::{
    AmpBlock, AmpUnit, AntiAliased, Band, BigVGAN, C8, C16, C32, C64, C128, C256, C512,
    Coefficients, ConvolutionTranspose, Edge, Lag, Lane, Latent, Lifted, Snake, Stage, Stages,
    Term, Waveform,
};
use furiosa_opt_kernels::modules::convolution::Convolution;
use furiosa_opt_kernels::tensor::memory::{Build, Memory};
use furiosa_opt_std::prelude::*;
use std::f64::consts::PI;
use std::marker::PhantomData;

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
    Stage<C1024, C512, 5, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C512, C256, 5, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C256, C128, 2, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C128, C64, 2, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C64, C32, 2, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C32, C16, 2, C, X>: for<'a> Build<Loader<'a>>,
    Stage<C16, C8, 2, C, X, Edge>: for<'a> Build<Loader<'a>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let stages = (
                children.ask(l.field("stage0", "", |l| l.rename(STAGES[0], Build::build)))?,
                children.ask(l.field("stage1", "", |l| l.rename(STAGES[1], Build::build)))?,
                children.ask(l.field("stage2", "", |l| l.rename(STAGES[2], Build::build)))?,
                children.ask(l.field("stage3", "", |l| l.rename(STAGES[3], Build::build)))?,
                children.ask(l.field("stage4", "", |l| l.rename(STAGES[4], Build::build)))?,
                children.ask(l.field("stage5", "", |l| l.rename(STAGES[5], Build::build)))?,
                children.ask(l.field("stage6", "", |l| l.rename(STAGES[6], Build::build)))?,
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

// # The periodic activation: its fixed-point periods and its filter bands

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

// # Transposed convolutions, whose taps a load orders by output phase

impl<In: AxisName, Out: AxisName, const STRIDE: usize, Chips: M + 'static, T, B, P> Load
    for ConvolutionTranspose<Coefficients<In, Out, STRIDE, Chips, T>, B, STRIDE, P>
where
    (T, B): Target<(Reader<Vec<bf16>>, Reader<Vec<f32>>)>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weight, bias) = l.leaf(|l| {
    const THREE: usize = 3;
    let (inputs, outputs) = (In::SIZE, Out::SIZE);
    let direction = l.field("weight_v", "weight_v", |l| l.name());
    let stored = l
        .checkpoint()
        .tensors
        .get(&direction)
        .map(|stored| stored.shape().to_vec());
    let kernel = match stored.as_deref() {
        Some(&[i, o, kernel]) if i == inputs && o == outputs && kernel >= STRIDE => kernel,
        Some(shape) => {
            l.read(&direction);
            return Err(Error::InvalidData {
                name: direction,
                reason: format!(
                    "shape {shape:?}, the leaf holds [{inputs}, {outputs}, at least {STRIDE}]"
                ),
            });
        }
        None => 0,
    };
    let mut children = Children::default();
    let weight = children.ask(l.normed(&[inputs, outputs, kernel]))?;
    let bias = children.ask(l.field("bias", "bias", |l| l.floats(&[outputs])))?;
    let (weight, bias) = children.node(weight.zip(bias))?;
    let padding = (kernel - STRIDE) / 2;
    let phased = weight.map(move |weight| {
        let mut phased = vec![bf16::from_f32(0.0); STRIDE * outputs * THREE * inputs];
        for phase in 0..STRIDE {
            for tap in 0..THREE {
                let at = (STRIDE * (2 - tap) + phase + padding).checked_sub(STRIDE);
                let Some(at) = at.filter(|&at| at < kernel) else {
                    continue;
                };
                for out in 0..outputs {
                    for input in 0..inputs {
                        let value = weight[(input * outputs + out) * kernel + at];
                        phased[((phase * outputs + out) * THREE + tap) * inputs + input] =
                            bf16::from_f32(value as f32);
                    }
                }
            }
        }
        phased.repeat(Chips::SIZE)
    });
    let bias = bias.map(|bias| bias.repeat(STRIDE * Chips::SIZE));
    Ok((phased, bias))
})?;
            Ok(Self {
                weight: Coefficients::new(weight),
                bias,
                pads: PhantomData,
            })
        })
    }
}

// # The last convolution, a band over the channels of each sample

fn band_values<C: AxisName, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<Reader<Vec<bf16>>, Error> {
    const TAPS: usize = 7;
    let channels = C::SIZE;
    let normed = loader.normed(&[1, channels, TAPS])?;
    Ok(normed.map(move |normed| {
        let band: Vec<bf16> = (0..Lane::SIZE)
            .flat_map(|lane| {
                let normed = &normed;
                (0..Term::SIZE * Lag::SIZE).flat_map(move |row| {
                    (0..channels).map(move |channel| {
                        let value = match row.checked_sub(lane).filter(|&tap| tap < TAPS) {
                            Some(tap) => normed[channel * TAPS + tap] as f32,
                            None => 0.0,
                        };
                        bf16::from_f32(value)
                    })
                })
            })
            .collect();
        band.repeat(Chips::SIZE)
    }))
}

impl<C: AxisName, Chips: M + 'static, T: Target<Reader<Vec<bf16>>>> Load
    for Convolution<Band<C, Chips, T>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "", |l| l.leaf(band_values::<C, Chips>))?;
            Ok(Self {
                weight,
                bias: (),
                pads: PhantomData,
            })
        })
    }
}

impl<C: AxisName, Chips: M + 'static, T: Target<Reader<Vec<bf16>>>> Load for Waveform<C, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let band = l.field("band", "", |l| l.leaf(band_values::<C, Chips>))?;
            Ok(Self {
                band,
                shape: PhantomData,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{Checkpoint, Loader, Transfer, tree};
    use crate::models::forward;
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::models::diffusion::minimax_h3::audio_vae::{
        FrameRows, Frames, LEAD, Span, Stereo,
    };
    use furiosa_opt_kernels::tensor::Chip;
    use std::collections::BTreeMap;

    axes![Channels = 8];
    type Signal = Span<32, 8, 29>;

    const TAPS: usize = 7;

    /// The stored coefficients as the checkpoint defines them, `[channel][tap]`: the direction
    /// over its norm, times the magnitude, in BF16.
    fn coefficients(magnitude: f32, direction: &[f32]) -> Vec<f64> {
        let norm = (direction.iter())
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        (direction.iter())
            .map(|&v| {
                let normalized = f64::from(magnitude) * f64::from(v) / norm;
                f64::from(bf16::from_f32(normalized as f32).to_f32())
            })
            .collect()
    }

    /// The waveform head as a load leaves it in HBM, from stored `weight_g` and `weight_v`.
    fn loaded(magnitude: f32, direction: &[f32], device: &mut Device) -> Waveform<Channels> {
        let stored = |values: &[f32], shape: [usize; 3]| {
            let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            Tensor::<host::Storage>::from_bytes(bytes, shape.to_vec(), Dtype::F32).unwrap()
        };
        let tensors = BTreeMap::from([
            (
                "conv_post.weight_g".to_owned(),
                stored(&[magnitude], [1, 1, 1]),
            ),
            (
                "conv_post.weight_v".to_owned(),
                stored(direction, [1, Channels::SIZE, TAPS]),
            ),
        ]);
        let source = Loader::new(&Checkpoint::from_tensors(tensors))
            .load_at::<<Waveform<Channels> as Transfer>::In<host::Storage>>("conv_post");
        tree::load::<Waveform<Channels>>(&source.unwrap(), device).unwrap()
    }

    /// Every tap in isolation checks orientation, stereo order, slice seams, and both padded
    /// edges. A signed multichannel case then checks accumulation and both clamp boundaries.
    #[tokio::test]
    async fn waveform_matches_independent_convolution_and_clamp() {
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        let samples = Signal::SAMPLES;
        let signal = |stereo: usize, row: usize, channel: usize| {
            ((row * 17 + channel * 11 + stereo * 7) % 61) as f32 / 8.0 - 3.75
        };
        let frame = <FrameRows<Signal>>::SIZE;
        let mut rows = vec![bf16::from_f32(0.0); Stereo::SIZE * frame * Channels::SIZE];
        for (at, value) in rows.iter_mut().enumerate() {
            let (row, channel) = (at / Channels::SIZE, at % Channels::SIZE);
            if let Some(live) = (row % frame).checked_sub(LEAD).filter(|&row| row < samples) {
                *value = bf16::from_f32(signal(row / frame, live, channel));
            }
        }
        let input: Frames<bf16, Channels, Signal> =
            HostTensor::<bf16, m![Stereo, { FrameRows<Signal> }, Channels]>::from_vec(rows)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        for case in 0..=TAPS {
            let impulse = case < TAPS;
            let (magnitude, direction): (f32, Vec<f32>) = if impulse {
                let mut direction = vec![0.0; Channels::SIZE * TAPS];
                direction[case * TAPS + case] = 1.0;
                (1.0, direction)
            } else {
                let ramp = (0..Channels::SIZE * TAPS).map(|i| (i as f32 - 23.0) / 32.0);
                (1.75, ramp.collect())
            };
            let layer = loaded(magnitude, &direction, &mut device);
            let output: HbmTensor<f32, Chip, m![Stereo, { Symbol<Signal> }]> =
                launch(forward, (&mut device, &layer, &input))
                    .await
                    .unwrap();
            let actual = output
                .to_host::<m![Stereo, { Symbol<Signal> }]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let weights = coefficients(magnitude, &direction);
            let mut clamped = [false; 2];
            for (at, &got) in actual.iter().enumerate() {
                let (stereo, row) = (at / Signal::SIZE, at % Signal::SIZE);
                let (mut sum, mut absolute) = (0.0f64, 0.0f64);
                for tap in 0..TAPS {
                    let Some(source) = (row + tap).checked_sub(3).filter(|&row| row < samples)
                    else {
                        continue;
                    };
                    for channel in 0..Channels::SIZE {
                        let product = weights[channel * TAPS + tap]
                            * f64::from(signal(stereo, source, channel));
                        sum += product;
                        absolute += product.abs();
                    }
                }
                clamped[0] |= sum < -1.0;
                clamped[1] |= sum > 1.0;
                let (got, want) = (f64::from(got), sum.clamp(-1.0, 1.0));
                // BF16 products are exact in FP32, so this bounds a sum of the 56 terms in any
                // order, and clamping cannot amplify its error.
                let bound = 56.0 * f64::from(f32::EPSILON) * absolute + 1e-7;
                assert!(
                    (got - want).abs() <= bound,
                    "case {case}, stereo {stereo}, row {row}: {got} vs {want}"
                );
                assert!((-1.0..=1.0).contains(&got));
            }
            if impulse {
                assert_eq!(clamped, [true, true], "impulse case {case}");
            }
        }
    }
}
