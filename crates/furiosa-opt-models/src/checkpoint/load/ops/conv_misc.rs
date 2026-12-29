//! [`Load`] implementations for convolution, reduction, index, pointwise, mapping, and collective
//! ops.

use std::f64::consts::PI;
use std::marker::PhantomData;

use furiosa_opt_kernels::ops::collective::{AllGather, AllReduce};
use furiosa_opt_kernels::ops::convolution::activation::Snake;
use furiosa_opt_kernels::ops::convolution::input::Lift;
use furiosa_opt_kernels::ops::convolution::output::{Band, Lag, Lane, Term, Waveform};
use furiosa_opt_kernels::ops::convolution::residual::{Mean as ResidualMean, Sum as ResidualSum};
use furiosa_opt_kernels::ops::convolution::transpose::{
    Coefficients as TransposeCoefficients, ConvolutionTranspose,
};
use furiosa_opt_kernels::ops::convolution::{Coefficients, Convolution};
use furiosa_opt_kernels::ops::index::gather::Gather;
use furiosa_opt_kernels::ops::index::scatter::{RegisterShape, Registers, Scatter};
use furiosa_opt_kernels::ops::index::table::{Derive, Grid, Pairs};
use furiosa_opt_kernels::ops::pointwise::SwiGlu;
use furiosa_opt_kernels::ops::pointwise::abs::Abs;
use furiosa_opt_kernels::ops::pointwise::activation::{
    Gelu, NewGelu, QuickGelu, Relu, Sigmoid, Silu, Tanh,
};
use furiosa_opt_kernels::ops::pointwise::add::Add;
use furiosa_opt_kernels::ops::pointwise::cast::Convert;
use furiosa_opt_kernels::ops::pointwise::clamp::Clamp;
use furiosa_opt_kernels::ops::pointwise::gated::Add as GatedAdd;
use furiosa_opt_kernels::ops::pointwise::multiply::{Multiply, QueryScale, Scale};
use furiosa_opt_kernels::ops::pointwise::rescale::Denormalize;
use furiosa_opt_kernels::ops::pointwise::softplus::Softplus;
use furiosa_opt_kernels::ops::pointwise::subtract::Subtract;
use furiosa_opt_kernels::ops::pointwise::sum::Sum as PointwiseSum;
use furiosa_opt_kernels::ops::reduction::Argmax;
use furiosa_opt_kernels::tensor::mapping::{Reshape, Split};
use furiosa_opt_kernels::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::load::{
    HostReader, RawReader, Target, load_raw, load_raw_const, load_raw_pair, load_triple,
};
use crate::checkpoint::{Checkpoint, Children, Load, Loader, Reader};

impl Loader<'_> {
    pub(in crate::checkpoint::load) fn normed(
        &mut self,
        shape: &[usize],
    ) -> Result<RawReader<f64>, Error> {
        let rows = shape[0];
        let mut children = Children::default();
        let magnitude =
            children.ask(self.field("weight_g", "weight_g", |l| l.floats(&[rows, 1, 1])))?;
        let direction = children.ask(self.field("weight_v", "weight_v", |l| l.floats(shape)))?;
        let (magnitude, direction) = children.node(magnitude.zip(direction))?;
        Ok(Reader::new(move || {
            let direction = direction.read()?;
            let normed = direction
                .chunks_exact(direction.len() / rows)
                .zip(magnitude.read()?)
                .flat_map(|(row, g)| {
                    let norm = row
                        .iter()
                        .map(|&v| f64::from(v).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    row.iter().map(move |&v| f64::from(g) * f64::from(v) / norm)
                });
            Ok(normed.collect())
        }))
    }
}

fn dense_coefficients<In: AxisName, Out: AxisName, Tap: AxisName, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, Error> {
    let (inputs, taps) = (In::SIZE, Tap::SIZE);
    let normed = loader.normed(&[Out::SIZE, inputs, taps])?;
    Ok(normed.map(move |normed| {
        let at = |index: usize| {
            let (out, tap, input) = (
                index / (taps * inputs),
                index / inputs % taps,
                index % inputs,
            );
            bf16::from_f32(normed[(out * inputs + input) * taps + tap] as f32)
        };
        let coefficients: Vec<bf16> = (0..normed.len()).map(at).collect();
        coefficients.repeat(Chips::SIZE)
    }))
}

fn band_values<C: AxisName, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, Error> {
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

fn transpose_phases<In: AxisName, Out: AxisName, const STRIDE: usize, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<bf16>, RawReader<f32>), Error> {
    const THREE: usize = 3;
    let (inputs, outputs) = (In::SIZE, Out::SIZE);
    let direction = loader.field("weight_v", "weight_v", |l| l.name());
    let stored = loader
        .source()
        .header(&direction)
        .map(|(_, shape)| shape.to_vec());
    let kernel = match stored.as_deref() {
        Some(&[i, o, kernel]) if i == inputs && o == outputs && kernel >= STRIDE => kernel,
        Some(shape) => {
            loader.read(&direction);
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
    let weight = children.ask(loader.normed(&[inputs, outputs, kernel]))?;
    let bias = children.ask(loader.field("bias", "bias", |l| l.floats(&[outputs])))?;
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
}

fn snake_forms<C: AxisName, Chips: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<i32, m![{ Chips }, { m![C] }]>,
        HostReader<i32, m![{ Chips }, { m![C] }]>,
        HostReader<f32, m![{ Chips }, { m![C] }]>,
    ),
    Error,
> {
    let mut children = Children::default();
    let alpha = children.ask(loader.field("alpha", "alpha", |l| l.floats(&[C::SIZE])))?;
    let beta = children.ask(loader.field("beta", "beta", |l| l.floats(&[C::SIZE])))?;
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
}

fn learned_registers<
    W: AxisName,
    const N: usize,
    Chips: M + 'static,
    const SHAPE: RegisterShape,
>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<f32>, Error> {
    const {
        if let RegisterShape::Batched(learned) = SHAPE {
            assert!(learned <= N);
        }
    }
    loader.reader(
        |dtype, shape| {
            match SHAPE {
                RegisterShape::Flattened => {
                    let rows: usize = shape
                        .split_last()
                        .map_or(0, |(_, rows)| rows.iter().product());
                    if shape.last() != Some(&W::SIZE) || rows > N {
                        return Err(format!(
                            "shape {shape:?}, the leaf holds at most {N} rows of {}",
                            W::SIZE
                        ));
                    }
                }
                RegisterShape::Batched(learned) => {
                    let expected = [1, learned, W::SIZE];
                    if shape != expected {
                        return Err(format!("shape {shape:?}, expected {expected:?}"));
                    }
                }
            }
            match dtype.is_float() {
                true => Ok(()),
                false => Err(format!("stored as {dtype}, the leaf holds FP32 values")),
            }
        },
        |view| {
            let mut values = Checkpoint::floats(view).expect("a float dtype was admitted");
            values.resize(N * W::SIZE, 0.0);
            Ok(values.repeat(Chips::SIZE))
        },
    )
}

// Convolution

impl<In: AxisName, Out: AxisName, Tap: AxisName, Chips: M + 'static, T, B, const D: usize, P> Load
    for Convolution<Coefficients<In, Out, Tap, Chips, T>, B, 1, D, P>
where
    T: Target<RawReader<bf16>>,
    B: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                load_raw(l, dense_coefficients::<In, Out, Tap, Chips>)
            }))?;
            let bias = children.ask(l.field("bias", "bias", B::load))?;
            let (weight, bias) = children.node(weight.zip(bias))?;
            Ok(Self {
                weight,
                bias,
                pads: PhantomData,
            })
        })
    }
}

impl<C: AxisName, Chips: M + 'static, T: Target<RawReader<bf16>>> Load
    for Convolution<Band<C, Chips, T>>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "", |l| load_raw(l, band_values::<C, Chips>))?;
            Ok(Self {
                weight,
                bias: (),
                pads: PhantomData,
            })
        })
    }
}

// ConvolutionTranspose

impl<In: AxisName, Out: AxisName, const STRIDE: usize, Chips: M + 'static, T, B, P> Load
    for ConvolutionTranspose<TransposeCoefficients<In, Out, STRIDE, Chips, T>, B, STRIDE, P>
where
    (T, B): Target<(RawReader<bf16>, RawReader<f32>)>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weight, bias) = load_raw_pair(l, transpose_phases::<In, Out, STRIDE, Chips>)?;
            Ok(Self {
                weight: TransposeCoefficients::new(weight),
                bias,
                pads: PhantomData,
            })
        })
    }
}

// Snake

impl<C: AxisName, Chips: M + 'static, I, F> Load for Snake<C, Chips, I, F>
where
    (I, I, F): Target<(
        HostReader<i32, m![{ Chips }, { m![C] }]>,
        HostReader<i32, m![{ Chips }, { m![C] }]>,
        HostReader<f32, m![{ Chips }, { m![C] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (periods, offset, weight) = load_triple(l, snake_forms::<C, Chips>)?;
            Ok(Self {
                periods,
                offset,
                weight,
                shape: PhantomData,
            })
        })
    }
}

// Waveform

impl<C: AxisName, Chips: M + 'static, T: Target<RawReader<bf16>>> Load for Waveform<C, Chips, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let band = l.field("band", "", |l| load_raw(l, band_values::<C, Chips>))?;
            Ok(Self {
                band,
                shape: PhantomData,
            })
        })
    }
}

impl Load for Lift {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for ResidualSum {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<P> Load for ResidualMean<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// Argmax

impl<V: AxisName, Chips: M, Indices: Target<RawReader<i32>>> Load for Argmax<V, Chips, Indices> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let indices = l.field("indices", "indices", |l| {
                load_raw_const(l, |_| {
                    let ranks: Vec<i32> = (0..V::SIZE)
                        .map(|index| (V::SIZE - 1 - index) as i32)
                        .collect();
                    Ok(Reader::ready(ranks.repeat(Chips::SIZE)))
                })
            })?;
            Ok(Self {
                indices,
                vocabulary: PhantomData,
            })
        })
    }
}

impl Load for Scatter {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// Registers

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M + 'static,
    T: Target<RawReader<f32>>,
    const SHAPE: RegisterShape,
> Load for Registers<W, AT, N, Chips, T, SHAPE>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let rows = l.field("rows", "", |l| {
                load_raw(l, learned_registers::<W, N, Chips, SHAPE>)
            })?;
            Ok(Self {
                rows,
                shape: PhantomData,
            })
        })
    }
}

impl Load for Gather {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

// Derive

impl<Rows: AxisName, Chips: M + 'static, X: Memory> Load for Derive<Rows, Chips, X>
where
    X::Tensor<i32, Chips, m![Rows, 1 # 8]>: Target<RawReader<i32>>,
    X::Tensor<i32, Chips, Grid<Rows>>: Target<RawReader<i32>>,
    X::Tensor<i32, Chips, Pairs<Rows>>: Target<RawReader<i32>>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        let lanes = |count: usize, value: &dyn Fn(usize) -> Option<usize>| -> Vec<i32> {
            let values = (0..count).map(|at| value(at).map_or(0, |index| index as i32));
            values.collect::<Vec<_>>().repeat(Chips::SIZE)
        };
        let row = Rows::SIZE;
        loader.strict(|l| {
            let iota = l.field("iota", "iota", |l| {
                load_raw_const(l, |_| {
                    Ok(Reader::ready(lanes(row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8)
                    })))
                })
            })?;
            let grid = l.field("grid", "grid", |l| {
                load_raw_const(l, |_| {
                    Ok(Reader::ready(lanes(row * row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8 / row)
                    })))
                })
            })?;
            let pairs = l.field("pairs", "pairs", |l| {
                load_raw_const(l, |_| {
                    Ok(Reader::ready(lanes(row * 8, &|at| {
                        (at % 8 < 4).then_some(at % 8)
                    })))
                })
            })?;
            Ok(Self { iota, grid, pairs })
        })
    }
}

impl Load for Add {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Relu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for QuickGelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Gelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for NewGelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Silu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Sigmoid {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Tanh {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Multiply {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for QueryScale {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for GatedAdd {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for SwiGlu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<D> Load for Convert<D> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Denormalize {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Softplus {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Lower, Upper> Load for Clamp<Lower, Upper> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Subtract {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl Load for Abs {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Output> Load for Reshape<Output> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Left, Right> Load for Split<Left, Right> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<P, Strategy> Load for AllGather<P, Strategy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<P> Load for AllReduce<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Factor: Load> Load for Scale<Factor> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<F: Load> Load for PointwiseSum<F> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::{Storage, Transfer, View, load_at, transfer};
    use crate::models::forward;
    use crate::tensor::{Dtype, Tensor, host};
    use furiosa_opt_kernels::ops::convolution::frames::{
        FrameRows, Frames, LEAD, Span, Stereo, Window,
    };
    use furiosa_opt_kernels::tensor::parallel::Chip;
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
        let source = load_at::<<Waveform<Channels> as Transfer>::In<Storage>>(
            View::from_tensors(&tensors),
            "conv_post",
        );
        transfer::load::<Waveform<Channels>>(&source.unwrap(), device).unwrap()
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
