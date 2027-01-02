//! Exact FP32 Euler update used by the MiniMax H3 model.
///
/// H3 first computes `x0 = sample + sigma * velocity`, then applies the scheduler ratio in a
/// second pair of multiplies and an add. Keep those rounding boundaries explicit: the algebraically
/// equivalent `sample + (sigma_next - sigma) * velocity` does not produce the same FP32 values.
use crate::Module;
use crate::modules::diffusion::Values;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// FP32 scheduler coefficients, replicated across the participating chips.
#[derive(DeviceSend)]
pub struct Coefficients<Chips: M = m![1]> {
    sigma: HbmTensor<f32, Chips, m![1 # 8]>,
    ratio: HbmTensor<f32, Chips, m![1 # 8]>,
    one_minus_ratio: HbmTensor<f32, Chips, m![1 # 8]>,
}

impl<Chips: M> Coefficients<Chips> {
    pub fn new(
        sigma: HbmTensor<f32, Chips, m![1 # 8]>,
        ratio: HbmTensor<f32, Chips, m![1 # 8]>,
        one_minus_ratio: HbmTensor<f32, Chips, m![1 # 8]>,
    ) -> Self {
        Self {
            sigma,
            ratio,
            one_minus_ratio,
        }
    }
}

/// H3's two-stage velocity-to-latent update for an FP32 tensor.
#[derive(DeviceSend)]
pub struct Update<S>(pub PhantomData<S>);

impl<S: M + 'static, Chips: M + 'static>
    Module<(Values<S, Chips>, Values<S, Chips>, Coefficients<Chips>)> for Update<S>
{
    type Output = Values<S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (sample, velocity, coefficients): (Values<S, Chips>, Values<S, Chips>, Coefficients<Chips>),
    ) -> Self::Output {
        update(device, &sample, &velocity, &coefficients)
    }
}

pub fn update<S: M + 'static, Chips: M + 'static>(
    device: &mut Device,
    sample: &Values<S, Chips>,
    velocity: &Values<S, Chips>,
    coefficients: &Coefficients<Chips>,
) -> Values<S, Chips> {
    use crate::ops::pointwise::{add::Add, multiply::Scale};

    let scaled_velocity = Scale::rows(device, velocity, &coefficients.sigma);
    let denoised = Add.forward(device, (sample, &scaled_velocity));
    let scaled_sample = Scale::rows(device, sample, &coefficients.ratio);
    let scaled_denoised = Scale::rows(device, &denoised, &coefficients.one_minus_ratio);
    Add.forward(device, (&scaled_sample, &scaled_denoised))
}
