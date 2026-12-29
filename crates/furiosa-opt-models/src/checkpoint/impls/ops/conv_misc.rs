//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! convolution, reduction, index, pointwise, mapping, and collective ops.

use std::f64::consts::PI;
use std::marker::PhantomData;
use std::sync::Arc;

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
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_std::prelude::*;

use crate::Error;
use crate::checkpoint::impls::{
    HostReader, RawReader, Target, load_raw, load_raw_const, load_raw_pair, load_triple, mapped,
    normed, replicated,
};
use crate::checkpoint::{Checkpoint, Children, Load, Loader};

fn ready_raw<D: Copy + Send + Sync + 'static>(values: Vec<D>) -> RawReader<D> {
    Arc::new(move || Ok(values.clone()))
}

fn dense_coefficients<In: AxisName, Out: AxisName, Tap: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, Error> {
    let (inputs, taps) = (In::SIZE, Tap::SIZE);
    let normed = normed(loader, &[Out::SIZE, inputs, taps])?;
    Ok(mapped(normed, move |normed: Vec<f64>| {
        let at = |index: usize| {
            let (out, tap, input) = (
                index / (taps * inputs),
                index / inputs % taps,
                index % inputs,
            );
            bf16::from_f32(normed[(out * inputs + input) * taps + tap] as f32)
        };
        let coefficients: Vec<bf16> = (0..normed.len()).map(at).collect();
        coefficients.repeat(X::SIZE)
    }))
}

fn band_values<C: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, Error> {
    const TAPS: usize = 7;
    let channels = C::SIZE;
    let normed = normed(loader, &[1, channels, TAPS])?;
    Ok(mapped(normed, move |normed: Vec<f64>| {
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
        band.repeat(X::SIZE)
    }))
}

fn transpose_phases<In: AxisName, Out: AxisName, const STRIDE: usize, X: M + 'static>(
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
    let weight = children.ask(normed(loader, &[inputs, outputs, kernel]))?;
    let bias = children.ask(loader.field("bias", "bias", |l| l.floats(&[outputs])))?;
    let (weight, bias) = children.node(weight.zip(bias))?;
    let padding = (kernel - STRIDE) / 2;
    let phased = mapped(weight, move |weight: Vec<f64>| {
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
        phased.repeat(X::SIZE)
    });
    let bias = mapped(bias, |bias: Vec<f32>| bias.repeat(STRIDE * X::SIZE));
    Ok((phased, bias))
}

fn snake_forms<C: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<f32, m![{ X }, { m![C] }]>,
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
    let periods = mapped(alpha, |alpha: Vec<f32>| -> Vec<i32> {
        let period = |a: f32| fixed(f64::from(a).exp() / PI, 30);
        alpha.into_iter().map(period).collect()
    });
    let offset = mapped(Arc::clone(&beta), |beta: Vec<f32>| -> Vec<i32> {
        beta.into_iter().map(|b| fixed(scale(b), 21)).collect()
    });
    let weight = mapped(beta, |beta: Vec<f32>| -> Vec<f32> {
        beta.into_iter().map(|b| -scale(b) as f32).collect()
    });
    Ok((
        replicated::<X, _, _>(periods),
        replicated::<X, _, _>(offset),
        replicated::<X, _, _>(weight),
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

impl<In: AxisName, Out: AxisName, Tap: AxisName, X: M + 'static, T, B, const D: usize, P> Load
    for Convolution<Coefficients<In, Out, Tap, X, T>, B, 1, D, P>
where
    T: Target<RawReader<bf16>>,
    B: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                load_raw(l, dense_coefficients::<In, Out, Tap, X>)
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

impl<C: AxisName, X: M + 'static, T: Target<RawReader<bf16>>> Load for Convolution<Band<C, X, T>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let weight = l.field("weight", "", |l| load_raw(l, band_values::<C, X>))?;
            Ok(Self {
                weight,
                bias: (),
                pads: PhantomData,
            })
        })
    }
}

leaves! {
    [W, B; const STRIDE: usize, const DILATION: usize, P] Convolution<W, B, STRIDE, DILATION, P>;
    In<Space> = Convolution<W::In<Space>, B::In<Space>, STRIDE, DILATION, P>;
    { weight: W, bias: B; pads: PhantomData }
}

// ConvolutionTranspose

impl<In: AxisName, Out: AxisName, const STRIDE: usize, X: M + 'static, T, B, P> Load
    for ConvolutionTranspose<TransposeCoefficients<In, Out, STRIDE, X, T>, B, STRIDE, P>
where
    (T, B): Target<(RawReader<bf16>, RawReader<f32>)>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weight, bias) = load_raw_pair(l, transpose_phases::<In, Out, STRIDE, X>)?;
            Ok(Self {
                weight: TransposeCoefficients::new(weight),
                bias,
                pads: PhantomData,
            })
        })
    }
}

leaves! {
    [W, B; const STRIDE: usize, P] ConvolutionTranspose<W, B, STRIDE, P>;
    In<Space> = ConvolutionTranspose<W::In<Space>, B::In<Space>, STRIDE, P>;
    { weight: W, bias: B; pads: PhantomData }
}

// Snake

impl<C: AxisName, X: M + 'static, I, F> Load for Snake<C, X, I, F>
where
    (I, I, F): Target<(
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<f32, m![{ X }, { m![C] }]>,
    )>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (periods, offset, weight) = load_triple(l, snake_forms::<C, X>)?;
            Ok(Self {
                periods,
                offset,
                weight,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [I, F; C: AxisName, X: M] Snake<C, X, I, F>;
    In<Space> = Snake<C, X, I::In<Space>, F::In<Space>>;
    {
        periods: I,
        offset: I,
        weight: F;
        shape: PhantomData,
    }
}

// Waveform

impl<C: AxisName, X: M + 'static, T: Target<RawReader<bf16>>> Load for Waveform<C, X, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let band = l.field("band", "", |l| load_raw(l, band_values::<C, X>))?;
            Ok(Self {
                band,
                shape: PhantomData,
            })
        })
    }
}

leaves! {
    [T; C: AxisName, X: M] Waveform<C, X, T>;
    In<Space> = Waveform<C, X, T::In<Space>>;
    { band: T; shape: PhantomData }
}

parameters! {
    Lift => Self,
    ResidualSum => Self,
    [P] ResidualMean<P> => Self(PhantomData),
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
                    Ok(ready_raw(ranks.repeat(Chips::SIZE)))
                })
            })?;
            Ok(Self {
                indices,
                vocabulary: PhantomData,
            })
        })
    }
}

leaves! {
    [Indices; V: AxisName, Chips: M] Argmax<V, Chips, Indices>;
    In<Space> = Argmax<V, Chips, Indices::In<Space>>;
    { indices: Indices; vocabulary: PhantomData }
}

parameters! {
    Scatter => Self,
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

leaves! {
    [T; W: AxisName, const AT: usize, const N: usize, Chips: M, const SHAPE: RegisterShape]
    Registers<W, AT, N, Chips, T, SHAPE>;
    In<Space> = Registers<W, AT, N, Chips, T::In<Space>, SHAPE>;
    { rows: T; shape: PhantomData }
}

parameters! {
    Gather => Self,
}

// Derive

impl<Rows: AxisName, Chips: M + 'static, Space: Memory> Load for Derive<Rows, Chips, Space>
where
    Space::Tensor<i32, Chips, m![Rows, 1 # 8]>: Target<RawReader<i32>>,
    Space::Tensor<i32, Chips, Grid<Rows>>: Target<RawReader<i32>>,
    Space::Tensor<i32, Chips, Pairs<Rows>>: Target<RawReader<i32>>,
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
                    Ok(ready_raw(lanes(row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8)
                    })))
                })
            })?;
            let grid = l.field("grid", "grid", |l| {
                load_raw_const(l, |_| {
                    Ok(ready_raw(lanes(row * row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8 / row)
                    })))
                })
            })?;
            let pairs = l.field("pairs", "pairs", |l| {
                load_raw_const(l, |_| {
                    Ok(ready_raw(lanes(row * 8, &|at| {
                        (at % 8 < 4).then_some(at % 8)
                    })))
                })
            })?;
            Ok(Self { iota, grid, pairs })
        })
    }
}

leaves! {
    [; Rows: AxisName, Chips: M + 'static] Derive<Rows, Chips, Hbm>;
    In<Space> = Derive<Rows, Chips, Space>;
    {
        iota: HbmTensor<i32, Chips, m![Rows, 1 # 8]>,
        grid: HbmTensor<i32, Chips, Grid<Rows>>,
        pairs: HbmTensor<i32, Chips, Pairs<Rows>>,
    }
}

parameters! {
    Add => Self,
    Relu => Self,
    QuickGelu => Self,
    Gelu => Self,
    NewGelu => Self,
    Silu => Self,
    Sigmoid => Self,
    Tanh => Self,
    Multiply => Self,
    QueryScale => Self,
    GatedAdd => Self,
    SwiGlu => Self,
    [D] Convert<D> => Self(PhantomData),
    Denormalize => Self,
    Softplus => Self,
    [Lower, Upper] Clamp<Lower, Upper> => Self(PhantomData),
    Subtract => Self,
    Abs => Self,
    [Output] Reshape<Output> => Self::new(),
    [Left, Right] Split<Left, Right> => Self::new(),
    [P, Strategy] AllGather<P, Strategy> => Self::default(),
    [P] AllReduce<P> => Self::default(),
}

parameters! {
    Scale<Factor> { 0: Factor = "" }
}

parameters! {
    PointwiseSum<F> { 0: F = "" }
}
