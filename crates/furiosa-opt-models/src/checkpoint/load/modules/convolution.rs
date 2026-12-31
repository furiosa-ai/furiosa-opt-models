//! [`Load`] implementations for convolutions, whose weights a checkpoint stores as a magnitude and a
//! direction.

use crate::Error;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::modules::convolution::{Coefficients, Convolution};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

impl Loader<'_> {
    pub(in crate::checkpoint::load) fn normed(
        &mut self,
        shape: &[usize],
    ) -> Result<Reader<Vec<f64>>, Error> {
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

impl<In: AxisName, Out: AxisName, Tap: AxisName, Chips: M + 'static, T, B, const D: usize, P> Load
    for Convolution<Coefficients<In, Out, Tap, Chips, T>, B, 1, D, P>
where
    T: Target<Reader<Vec<bf16>>>,
    B: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", |l| {
                l.leaf(|l| {
                    let (inputs, taps) = (In::SIZE, Tap::SIZE);
                    let normed = l.normed(&[Out::SIZE, inputs, taps])?;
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
                })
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
