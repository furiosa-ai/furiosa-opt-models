//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for convolution,
//! reduction, index, pointwise, mapping, and collective ops.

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
use furiosa_opt_kernels::ops::index::table::derive::Derive;
use furiosa_opt_kernels::ops::index::table::{Grid, Pairs};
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

use crate::checkpoint::impls::{
    HostReader, RawPairTarget, RawReader, RawTarget, TripleTarget, ready_vec,
};
use crate::checkpoint::{
    Checkpoint, Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer,
    ZipOp,
};

fn ready_raw<D: Copy + Send + Sync + 'static>(values: Vec<D>) -> RawReader<D> {
    Arc::new(move || Ok(values.clone()))
}

fn normed(loader: &mut Loader<'_>, shape: &[usize]) -> Result<Vec<f64>, LoadError> {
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

fn dense_coefficients<In: AxisName, Out: AxisName, Tap: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, LoadError> {
    let (inputs, taps) = (In::SIZE, Tap::SIZE);
    let normed = normed(loader, &[Out::SIZE, inputs, taps])?;
    let at = |index: usize| {
        let (out, tap, input) = (
            index / (taps * inputs),
            index / inputs % taps,
            index % inputs,
        );
        bf16::from_f32(normed[(out * inputs + input) * taps + tap] as f32)
    };
    let coefficients: Vec<bf16> = (0..normed.len()).map(at).collect();
    Ok(ready_raw(coefficients.repeat(X::SIZE)))
}

fn band_values<C: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<bf16>, LoadError> {
    const TAPS: usize = 7;
    let channels = C::SIZE;
    let normed = normed(loader, &[1, channels, TAPS])?;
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
    Ok(ready_raw(band.repeat(X::SIZE)))
}

fn transpose_phases<In: AxisName, Out: AxisName, const STRIDE: usize, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<bf16>, RawReader<f32>), LoadError> {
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
            return Err(LoadError::InvalidData {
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
    let mut phased = vec![0.0_f64; STRIDE * outputs * THREE * inputs];
    for phase in 0..STRIDE {
        for tap in 0..THREE {
            let at = (STRIDE * (2 - tap) + phase + padding).checked_sub(STRIDE);
            let Some(at) = at.filter(|&at| at < kernel) else {
                continue;
            };
            for out in 0..outputs {
                for input in 0..inputs {
                    phased[((phase * outputs + out) * THREE + tap) * inputs + input] =
                        weight[(input * outputs + out) * kernel + at];
                }
            }
        }
    }
    let phased: Vec<bf16> = phased.iter().map(|&v| bf16::from_f32(v as f32)).collect();
    let bias = bias.repeat(STRIDE);
    Ok((
        ready_raw(phased.repeat(X::SIZE)),
        ready_raw(bias.repeat(X::SIZE)),
    ))
}

fn snake_forms<C: AxisName, X: M + 'static>(
    loader: &mut Loader<'_>,
) -> Result<
    (
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<i32, m![{ X }, { m![C] }]>,
        HostReader<f32, m![{ X }, { m![C] }]>,
    ),
    LoadError,
> {
    let mut children = Children::default();
    let alpha = children.ask(loader.field("alpha", "alpha", |l| l.floats(&[C::SIZE])))?;
    let beta = children.ask(loader.field("beta", "beta", |l| l.floats(&[C::SIZE])))?;
    let (alpha, beta) = children.node(alpha.zip(beta))?;
    let fixed = |value: f64, bits: i32| (value * 2f64.powi(bits)).round_ties_even() as i32;
    let period = |a: &f32| fixed(f64::from(*a).exp() / PI, 30);
    let periods: Vec<i32> = alpha.iter().map(period).collect();
    let scale = |b: &f32| 0.5 / (f64::from(*b).exp() + 1e-9);
    let offset: Vec<i32> = beta.iter().map(|b| fixed(scale(b), 21)).collect();
    let weight: Vec<f32> = beta.iter().map(|b| -scale(b) as f32).collect();
    Ok((
        ready_vec(periods.repeat(X::SIZE)),
        ready_vec(offset.repeat(X::SIZE)),
        ready_vec(weight.repeat(X::SIZE)),
    ))
}

fn learned_registers<
    W: AxisName,
    const N: usize,
    Chips: M + 'static,
    const SHAPE: RegisterShape,
>(
    loader: &mut Loader<'_>,
) -> Result<RawReader<f32>, LoadError> {
    const {
        if let RegisterShape::Batched(learned) = SHAPE {
            assert!(learned <= N);
        }
    }
    let (name, view) = loader.tensor()?;
    let invalid = |reason| LoadError::InvalidData {
        name: name.clone(),
        reason,
    };
    let shape = view.shape();
    match SHAPE {
        RegisterShape::Flattened => {
            let rows: usize = shape
                .split_last()
                .map_or(0, |(_, rows)| rows.iter().product());
            if shape.last() != Some(&W::SIZE) || rows > N {
                return Err(invalid(format!(
                    "shape {shape:?}, the leaf holds at most {N} rows of {}",
                    W::SIZE
                )));
            }
        }
        RegisterShape::Batched(learned) => {
            let expected = [1, learned, W::SIZE];
            if shape != expected {
                return Err(invalid(format!("shape {shape:?}, expected {expected:?}")));
            }
        }
    }
    let mut values = Checkpoint::floats(&view).ok_or_else(|| {
        invalid(format!(
            "stored as {:?}, the leaf holds FP32 values",
            view.dtype()
        ))
    })?;
    values.resize(N * W::SIZE, 0.0);
    Ok(ready_raw(values.repeat(Chips::SIZE)))
}

// Convolution

impl<W: Footprint, B: Footprint, const STRIDE: usize, const DILATION: usize, P> Footprint
    for Convolution<W, B, STRIDE, DILATION, P>
{
    const SIZE: usize = W::SIZE + B::SIZE;
}

impl<In: AxisName, Out: AxisName, Tap: AxisName, X: M + 'static, T, B, const D: usize, P> Load
    for Convolution<Coefficients<In, Out, Tap, X, T>, B, 1, D, P>
where
    T: RawTarget<bf16>,
    B: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                Coefficients::<In, Out, Tap, X, T>::from_raw(
                    l,
                    dense_coefficients::<In, Out, Tap, X>,
                )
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

impl<C: AxisName, X: M + 'static, T: RawTarget<bf16>> Load for Convolution<Band<C, X, T>> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let weight = l.field("weight", "", |l| {
                Band::<C, X, T>::from_raw(l, band_values::<C, X>)
            })?;
            Ok(Self {
                weight,
                bias: (),
                pads: PhantomData,
            })
        })
    }
}

impl<W: Transfer, B: Transfer, const STRIDE: usize, const DILATION: usize, P> Transfer
    for Convolution<W, B, STRIDE, DILATION, P>
{
    type In<X: Memory> = Convolution<W::In<X>, B::In<X>, STRIDE, DILATION, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| W::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(Convolution {
            weight,
            bias,
            pads: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            W::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(Convolution {
            weight,
            bias,
            pads: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            W::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// ConvolutionTranspose

impl<W: Footprint, B: Footprint, const STRIDE: usize, P> Footprint
    for ConvolutionTranspose<W, B, STRIDE, P>
{
    const SIZE: usize = W::SIZE + B::SIZE;
}

impl<In: AxisName, Out: AxisName, const STRIDE: usize, X: M + 'static, T, B, P> Load
    for ConvolutionTranspose<TransposeCoefficients<In, Out, STRIDE, X, T>, B, STRIDE, P>
where
    (T, B): RawPairTarget<bf16, f32>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (weight, bias) =
                <(TransposeCoefficients<In, Out, STRIDE, X, T>, B)>::from_raw_pair(
                    l,
                    transpose_phases::<In, Out, STRIDE, X>,
                )?;
            Ok(Self {
                weight,
                bias,
                pads: PhantomData,
            })
        })
    }
}

impl<W: Transfer, B: Transfer, const STRIDE: usize, P> Transfer
    for ConvolutionTranspose<W, B, STRIDE, P>
{
    type In<X: Memory> = ConvolutionTranspose<W::In<X>, B::In<X>, STRIDE, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| W::map::<From, To, O>(&from.weight, op, p))?;
        let bias = path.push("bias", |p| B::map::<From, To, O>(&from.bias, op, p))?;
        Ok(ConvolutionTranspose {
            weight,
            bias,
            pads: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            W::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let bias = path.push("bias", |p| {
            B::zip::<Base, Patch, Out, O>(&base.bias, &patch.bias, op, p)
        })?;
        Ok(ConvolutionTranspose {
            weight,
            bias,
            pads: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            W::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("bias", |p| {
            B::overwrite::<Target, Patch, O>(&mut target.bias, &patch.bias, op, p)
        })
    }
}

// Snake

impl<C: AxisName, X: M, I: Footprint, F: Footprint> Footprint for Snake<C, X, I, F> {
    const SIZE: usize = I::SIZE + I::SIZE + F::SIZE;
}

impl<C: AxisName, X: M + 'static, I, F> Load for Snake<C, X, I, F>
where
    (I, I, F): TripleTarget<
            i32,
            m![{ X }, { m![C] }],
            i32,
            m![{ X }, { m![C] }],
            f32,
            m![{ X }, { m![C] }],
        >,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let (periods, offset, weight) = <(I, I, F)>::from_triple(l, snake_forms::<C, X>)?;
            Ok(Self {
                periods,
                offset,
                weight,
                shape: PhantomData,
            })
        })
    }
}

impl<C: AxisName, X: M, I: Transfer, F: Transfer> Transfer for Snake<C, X, I, F> {
    type In<T: Memory> = Snake<C, X, I::In<T>, F::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let periods = path.push("periods", |p| I::map::<From, To, O>(&from.periods, op, p))?;
        let offset = path.push("offset", |p| I::map::<From, To, O>(&from.offset, op, p))?;
        let weight = path.push("weight", |p| F::map::<From, To, O>(&from.weight, op, p))?;
        Ok(Snake {
            periods,
            offset,
            weight,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let periods = path.push("periods", |p| {
            I::zip::<Base, Patch, Out, O>(&base.periods, &patch.periods, op, p)
        })?;
        let offset = path.push("offset", |p| {
            I::zip::<Base, Patch, Out, O>(&base.offset, &patch.offset, op, p)
        })?;
        let weight = path.push("weight", |p| {
            F::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        Ok(Snake {
            periods,
            offset,
            weight,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("periods", |p| {
            I::overwrite::<Target, Patch, O>(&mut target.periods, &patch.periods, op, p)
        })?;
        path.push("offset", |p| {
            I::overwrite::<Target, Patch, O>(&mut target.offset, &patch.offset, op, p)
        })?;
        path.push("weight", |p| {
            F::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })
    }
}

// Waveform

impl<C: AxisName, X: M, T: Footprint> Footprint for Waveform<C, X, T> {
    const SIZE: usize = T::SIZE;
}

impl<C: AxisName, X: M + 'static, T: RawTarget<bf16>> Load for Waveform<C, X, T> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let band = l.field("band", "", |l| T::from_raw(l, band_values::<C, X>))?;
            Ok(Self {
                band,
                shape: PhantomData,
            })
        })
    }
}

impl<C: AxisName, X: M, T: Transfer> Transfer for Waveform<C, X, T> {
    type In<R: Memory> = Waveform<C, X, T::In<R>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let band = path.push("band", |p| T::map::<From, To, O>(&from.band, op, p))?;
        Ok(Waveform {
            band,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let band = path.push("band", |p| {
            T::zip::<Base, Patch, Out, O>(&base.band, &patch.band, op, p)
        })?;
        Ok(Waveform {
            band,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("band", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.band, &patch.band, op, p)
        })
    }
}

// Lift

impl Footprint for Lift {
    const SIZE: usize = 0;
}

impl Load for Lift {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Lift {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// convolution::residual::Sum

impl Footprint for ResidualSum {
    const SIZE: usize = 0;
}

impl Load for ResidualSum {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for ResidualSum {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// convolution::residual::Mean

impl<P> Footprint for ResidualMean<P> {
    const SIZE: usize = 0;
}

impl<P> Load for ResidualMean<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<P> Transfer for ResidualMean<P> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// Argmax

impl<V: AxisName, Chips: M, Indices: Footprint> Footprint for Argmax<V, Chips, Indices> {
    const SIZE: usize = Indices::SIZE;
}

impl<V: AxisName, Chips: M, Indices: RawTarget<i32>> Load for Argmax<V, Chips, Indices> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let indices = l.field("indices", "indices", |l| {
                Indices::from_raw_const(l, |_| {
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

impl<V: AxisName, Chips: M, Indices: Transfer> Transfer for Argmax<V, Chips, Indices> {
    type In<X: Memory> = Argmax<V, Chips, Indices::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let indices = path.push("indices", |p| {
            Indices::map::<From, To, O>(&from.indices, op, p)
        })?;
        Ok(Argmax {
            indices,
            vocabulary: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let indices = path.push("indices", |p| {
            Indices::zip::<Base, Patch, Out, O>(&base.indices, &patch.indices, op, p)
        })?;
        Ok(Argmax {
            indices,
            vocabulary: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("indices", |p| {
            Indices::overwrite::<Target, Patch, O>(&mut target.indices, &patch.indices, op, p)
        })
    }
}

// Scatter

impl Footprint for Scatter {
    const SIZE: usize = 0;
}

impl Load for Scatter {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Scatter {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// Registers

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M,
    T: Footprint,
    const SHAPE: RegisterShape,
> Footprint for Registers<W, AT, N, Chips, T, SHAPE>
{
    const SIZE: usize = T::SIZE;
}

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M + 'static,
    T: RawTarget<f32>,
    const SHAPE: RegisterShape,
> Load for Registers<W, AT, N, Chips, T, SHAPE>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let rows = l.field("rows", "", |l| {
                T::from_raw(l, learned_registers::<W, N, Chips, SHAPE>)
            })?;
            Ok(Self {
                rows,
                shape: PhantomData,
            })
        })
    }
}

impl<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M,
    T: Transfer,
    const SHAPE: RegisterShape,
> Transfer for Registers<W, AT, N, Chips, T, SHAPE>
{
    type In<X: Memory> = Registers<W, AT, N, Chips, T::In<X>, SHAPE>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let rows = path.push("rows", |p| T::map::<From, To, O>(&from.rows, op, p))?;
        Ok(Registers {
            rows,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let rows = path.push("rows", |p| {
            T::zip::<Base, Patch, Out, O>(&base.rows, &patch.rows, op, p)
        })?;
        Ok(Registers {
            rows,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("rows", |p| {
            T::overwrite::<Target, Patch, O>(&mut target.rows, &patch.rows, op, p)
        })
    }
}

// Gather

impl Footprint for Gather {
    const SIZE: usize = 0;
}

impl Load for Gather {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Gather {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// Derive

impl<Rows: AxisName, Chips: M + 'static, X: Memory> Footprint for Derive<Rows, Chips, X>
where
    X::Tensor<i32, Chips, m![Rows, 1 # 8]>: Footprint,
    X::Tensor<i32, Chips, Grid<Rows>>: Footprint,
    X::Tensor<i32, Chips, Pairs<Rows>>: Footprint,
{
    const SIZE: usize = <X::Tensor<i32, Chips, m![Rows, 1 # 8]> as Footprint>::SIZE
        + <X::Tensor<i32, Chips, Grid<Rows>> as Footprint>::SIZE
        + <X::Tensor<i32, Chips, Pairs<Rows>> as Footprint>::SIZE;
}

impl<Rows: AxisName, Chips: M + 'static, X: Memory> Load for Derive<Rows, Chips, X>
where
    X::Tensor<i32, Chips, m![Rows, 1 # 8]>: RawTarget<i32>,
    X::Tensor<i32, Chips, Grid<Rows>>: RawTarget<i32>,
    X::Tensor<i32, Chips, Pairs<Rows>>: RawTarget<i32>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let lanes = |count: usize, value: &dyn Fn(usize) -> Option<usize>| -> Vec<i32> {
            let values = (0..count).map(|at| value(at).map_or(0, |index| index as i32));
            values.collect::<Vec<_>>().repeat(Chips::SIZE)
        };
        let row = Rows::SIZE;
        loader.strict(|l| {
            let iota = l.field("iota", "iota", |l| {
                <X::Tensor<i32, Chips, m![Rows, 1 # 8]>>::from_raw_const(l, |_| {
                    Ok(ready_raw(lanes(row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8)
                    })))
                })
            })?;
            let grid = l.field("grid", "grid", |l| {
                <X::Tensor<i32, Chips, Grid<Rows>>>::from_raw_const(l, |_| {
                    Ok(ready_raw(lanes(row * row * 8, &|at| {
                        (at % 8 == 0).then_some(at / 8 / row)
                    })))
                })
            })?;
            let pairs = l.field("pairs", "pairs", |l| {
                <X::Tensor<i32, Chips, Pairs<Rows>>>::from_raw_const(l, |_| {
                    Ok(ready_raw(lanes(row * 8, &|at| {
                        (at % 8 < 4).then_some(at % 8)
                    })))
                })
            })?;
            Ok(Self { iota, grid, pairs })
        })
    }
}

impl<Rows: AxisName, Chips: M + 'static> Transfer for Derive<Rows, Chips, Hbm> {
    type In<X: Memory> = Derive<Rows, Chips, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let iota = path.push("iota", |p| op.leaf(&from.iota, p))?;
        let grid = path.push("grid", |p| op.leaf(&from.grid, p))?;
        let pairs = path.push("pairs", |p| op.leaf(&from.pairs, p))?;
        Ok(Derive { iota, grid, pairs })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let iota = path.push("iota", |p| op.leaf(&base.iota, &patch.iota, p))?;
        let grid = path.push("grid", |p| op.leaf(&base.grid, &patch.grid, p))?;
        let pairs = path.push("pairs", |p| op.leaf(&base.pairs, &patch.pairs, p))?;
        Ok(Derive { iota, grid, pairs })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("iota", |p| op.leaf(&mut target.iota, &patch.iota, p))?;
        path.push("grid", |p| op.leaf(&mut target.grid, &patch.grid, p))?;
        path.push("pairs", |p| op.leaf(&mut target.pairs, &patch.pairs, p))
    }
}

// pointwise::add::Add

impl Footprint for Add {
    const SIZE: usize = 0;
}

impl Load for Add {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Add {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::activation

impl Footprint for Relu {
    const SIZE: usize = 0;
}

impl Load for Relu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Relu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for QuickGelu {
    const SIZE: usize = 0;
}

impl Load for QuickGelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for QuickGelu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for Gelu {
    const SIZE: usize = 0;
}

impl Load for Gelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Gelu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for NewGelu {
    const SIZE: usize = 0;
}

impl Load for NewGelu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for NewGelu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for Silu {
    const SIZE: usize = 0;
}

impl Load for Silu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Silu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for Sigmoid {
    const SIZE: usize = 0;
}

impl Load for Sigmoid {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Sigmoid {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for Tanh {
    const SIZE: usize = 0;
}

impl Load for Tanh {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Tanh {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::multiply

impl<Factor: Footprint> Footprint for Scale<Factor> {
    const SIZE: usize = Factor::SIZE;
}

impl<Factor: Load> Load for Scale<Factor> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Factor::load).map(Self))
    }
}

impl<Factor: Transfer> Transfer for Scale<Factor> {
    type In<X: Memory> = Scale<Factor::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| Factor::map::<From, To, O>(&from.0, op, p))
            .map(Scale)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            Factor::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(Scale)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Factor::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

impl Footprint for Multiply {
    const SIZE: usize = 0;
}

impl Load for Multiply {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Multiply {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

impl Footprint for QueryScale {
    const SIZE: usize = 0;
}

impl Load for QueryScale {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for QueryScale {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::gated::Add

impl Footprint for GatedAdd {
    const SIZE: usize = 0;
}

impl Load for GatedAdd {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for GatedAdd {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::SwiGlu

impl Footprint for SwiGlu {
    const SIZE: usize = 0;
}

impl Load for SwiGlu {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for SwiGlu {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::cast::Convert

impl<D> Footprint for Convert<D> {
    const SIZE: usize = 0;
}

impl<D> Load for Convert<D> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<D> Transfer for Convert<D> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::rescale::Denormalize

impl Footprint for Denormalize {
    const SIZE: usize = 0;
}

impl Load for Denormalize {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Denormalize {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::softplus::Softplus

impl Footprint for Softplus {
    const SIZE: usize = 0;
}

impl Load for Softplus {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Softplus {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::clamp::Clamp

impl<Lower, Upper> Footprint for Clamp<Lower, Upper> {
    const SIZE: usize = 0;
}

impl<Lower, Upper> Load for Clamp<Lower, Upper> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<Lower, Upper> Transfer for Clamp<Lower, Upper> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::subtract::Subtract

impl Footprint for Subtract {
    const SIZE: usize = 0;
}

impl Load for Subtract {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Subtract {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::abs::Abs

impl Footprint for Abs {
    const SIZE: usize = 0;
}

impl Load for Abs {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for Abs {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// pointwise::sum::Sum

impl<F: Footprint> Footprint for PointwiseSum<F> {
    const SIZE: usize = F::SIZE;
}

impl<F: Load> Load for PointwiseSum<F> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", F::load).map(Self))
    }
}

impl<F: Transfer> Transfer for PointwiseSum<F> {
    type In<X: Memory> = PointwiseSum<F::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| F::map::<From, To, O>(&from.0, op, p))
            .map(PointwiseSum)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            F::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(PointwiseSum)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            F::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// tensor::mapping::Reshape

impl<Output> Footprint for Reshape<Output> {
    const SIZE: usize = 0;
}

impl<Output> Load for Reshape<Output> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<Output> Transfer for Reshape<Output> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// tensor::mapping::Split

impl<Left, Right> Footprint for Split<Left, Right> {
    const SIZE: usize = 0;
}

impl<Left, Right> Load for Split<Left, Right> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self(PhantomData)))
    }
}

impl<Left, Right> Transfer for Split<Left, Right> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self(PhantomData))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// ops::collective::AllGather

impl<P, Strategy> Footprint for AllGather<P, Strategy> {
    const SIZE: usize = 0;
}

impl<P, Strategy> Load for AllGather<P, Strategy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::default()))
    }
}

impl<P, Strategy> Transfer for AllGather<P, Strategy> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// ops::collective::AllReduce

impl<P> Footprint for AllReduce<P> {
    const SIZE: usize = 0;
}

impl<P> Load for AllReduce<P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self::default()))
    }
}

impl<P> Transfer for AllReduce<P> {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self::default())
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}
