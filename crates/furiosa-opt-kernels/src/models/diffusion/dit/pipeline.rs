//! Class-conditioned DDIM generation; noise and the complete timestep schedule are caller inputs.
use super::{Channels, Columns, Height, IN_CHANNELS, OUT_CHANNELS, SAMPLE_SIZE};
use crate::Module;
use crate::functional::convolution::Double;
use crate::functional::elementwise::lerp::Weight;
use crate::models::diffusion::autoencoder_kl;
use crate::modules::diffusion::{self, Values, guidance};
use crate::modules::elementwise::{Denormalize, Scale};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;

/// Passes the caller's class conditioning directly to the denoiser.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct PassCondition;

impl<X> Module<X> for PassCondition {
    type Output = X;

    fn forward(&self, _: &mut Device, input: X) -> X {
        input
    }
}

/// Selects the initial noise sample, ignoring the class conditioning.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct SelectNoise;

impl<X, Y> Module<(X, Y)> for SelectNoise {
    type Output = X;

    fn forward(&self, _: &mut Device, (noise, _): (X, Y)) -> X {
        noise
    }
}

/// Class-conditioned DDIM integration followed by latent decoding.
pub type DiTPipeline = diffusion::Pipeline<
    PassCondition,
    SelectNoise,
    diffusion::Sampler<diffusion::Guider<super::Transformer2DModel, Combination>, Update>,
    Decode,
>;

/// Classifier-free combination of conditioned and unconditioned predictions.
pub type Combination = guidance::Combine<PredictionShape, SampleShape>;

/// Deterministic DDIM latent update from an epsilon prediction, over the caller's training-timestep
/// schedule.
#[derive(DeviceSend)]
pub struct Update {
    pub(crate) alpha: Values<m![Training]>,
    pub(crate) terminal: Values<m![1 # 8]>,
    pub(crate) limit: Values<m![1 # 8]>,
}

impl Update {
    pub fn new(
        alpha: Values<m![Training]>,
        terminal: Values<m![1 # 8]>,
        limit: Values<m![1 # 8]>,
    ) -> Self {
        Self {
            alpha,
            terminal,
            limit,
        }
    }
}

/// Current training index and the previous one; a negative previous index ends the trajectory.
#[derive(DeviceSend)]
pub struct Timestep {
    pub current: HbmTensor<i32, m![1], m![1]>,
    pub previous: HbmTensor<i32, m![1], m![1]>,
}

/// Reverses latent scaling, decodes RGB, and clips pixels to [0, 1].
#[derive(DeviceSend)]
pub struct Decode {
    pub scale: Scale<Weight>,
    pub decoder: Decoder,
    pub denormalize: Denormalize,
}

impl<I, S, D, O> Module<I> for Decode
where
    Scale<Weight>: Module<I, Output = S>,
    Decoder: for<'a> Module<&'a S, Output = D>,
    Denormalize: for<'d> Module<&'d D, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let scaled = self.scale.forward(&mut *device, input);
        let decoded = self.decoder.forward(&mut *device, &scaled);
        self.denormalize.forward(device, &decoded)
    }
}

/// Three-stage convolutional decoder with a projected four-channel latent.
pub type Decoder = autoencoder_kl::Decoder<
    Channels<3>,
    Channels<IN_CHANNELS>,
    autoencoder_kl::Channels<128>,
    autoencoder_kl::Channels<256>,
    autoencoder_kl::Channels<512>,
    autoencoder_kl::Channels<32>,
    2,
>;

/// Four-channel latent image in channel, row, column order.
pub type SampleShape = m![
    {Symbol<Channels<IN_CHANNELS>>},
    {Symbol<Height<SAMPLE_SIZE>>},
    {Symbol<Columns<SAMPLE_SIZE>>}
];

/// Eight channels containing noise and variance predictions.
pub type PredictionShape = m![
    {Symbol<Channels<OUT_CHANNELS>>},
    {Symbol<Height<SAMPLE_SIZE>>},
    {Symbol<Columns<SAMPLE_SIZE>>}
];

type Expanded<A> = Double<Double<Double<A>>>;

/// RGB image after three spatial upsampling stages.
pub type PixelShape = m![
    {Symbol<Channels<3>>},
    {Symbol<Expanded<Height<SAMPLE_SIZE>>>},
    {Symbol<Expanded<Columns<SAMPLE_SIZE>>>}
];

/// RGB samples rescaled and clipped to [0, 1].
pub type Pixels = HbmTensor<f32, m![1], PixelShape>;

/// Paired prediction times, classifier-free scale, and DDIM update timestep.
pub type Step = (([Scalar<f32>; 2], Weight), Timestep);

axes![Training = 1000];
