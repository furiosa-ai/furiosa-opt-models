//! [`Load`] of the transposed convolutions, whose taps a load orders by output phase.

use crate::Error;
use crate::checkpoint::load::Target;
use crate::checkpoint::{Children, Load, Loader, Reader};
use furiosa_opt_kernels::models::diffusion::minimax_h3::audio::transpose::{
    Coefficients, ConvolutionTranspose,
};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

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
        .source()
        .header(&direction)
        .map(|(_, shape)| shape.to_vec());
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
