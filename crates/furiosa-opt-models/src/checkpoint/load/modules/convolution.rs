//! [`Load`] implementations for convolutions, whose weights a checkpoint stores as a magnitude and a
//! direction.

use crate::Error;
use crate::checkpoint::load::{RawReader, Target};
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::kernels::convolution::Coefficients;
use furiosa_opt_kernels::kernels::convolution::transpose::Coefficients as TransposeCoefficients;
use furiosa_opt_kernels::modules::convolution::{Convolution, ConvolutionTranspose};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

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
                l.leaf(dense_coefficients::<In, Out, Tap, Chips>)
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

// ConvolutionTranspose

impl<In: AxisName, Out: AxisName, const STRIDE: usize, Chips: M + 'static, T, B, P> Load
    for ConvolutionTranspose<TransposeCoefficients<In, Out, STRIDE, Chips, T>, B, STRIDE, P>
where
    (T, B): Target<(RawReader<bf16>, RawReader<f32>)>,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let (weight, bias) = l.leaf(transpose_phases::<In, Out, STRIDE, Chips>)?;
            Ok(Self {
                weight: TransposeCoefficients::new(weight),
                bias,
                pads: PhantomData,
            })
        })
    }
}
