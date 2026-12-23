//! Class-conditioned DDIM generation; noise and the complete timestep schedule are caller inputs.
use super::{Channels, Columns, Height, IN_CHANNELS, OUT_CHANNELS, SAMPLE_SIZE};
use crate::Module;
use crate::models::Scalar;
use crate::{
    models::diffusion::autoencoder,
    modules::diffusion::{self, ddim},
    ops::{
        convolution::Double,
        pointwise::{guidance, multiply::Scale, rescale::Denormalize},
    },
};
use furiosa_opt_std::prelude::*;

/// Passes the caller's class conditioning directly to the denoiser.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct PassCondition;

impl<X> !crate::Op<X> for PassCondition {}

impl<X, Env> Module<X, Env, &mut ()> for PassCondition {
    type Output = X;

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), input: X) -> X {
        input
    }
}

/// Selects the initial noise sample, ignoring the class conditioning.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct SelectNoise;

impl<X> !crate::Op<X> for SelectNoise {}

impl<X, Y, Env> Module<(X, Y), Env, &mut ()> for SelectNoise {
    type Output = X;

    fn forward(&self, _: &mut Device, _: Env, _: &mut (), (noise, _): (X, Y)) -> X {
        noise
    }
}

/// Class-conditioned DDIM integration followed by latent decoding.
pub type Model = diffusion::Pipeline<
    PassCondition,
    SelectNoise,
    diffusion::Sampler<diffusion::Guider<super::Model, Combination>, Update>,
    Decode,
>;

/// Classifier-free combination of conditioned and unconditioned predictions.
pub type Combination = guidance::Combine<PredictionShape, SampleShape>;

/// DDIM latent update using the caller's training-timestep schedule.
pub type Update = ddim::Update<SampleShape, Training>;

/// Reverses latent scaling, decodes RGB, and clips pixels to [0, 1].
#[derive(DeviceSend)]
pub struct Decode {
    pub scale: Scale<guidance::Factor>,
    pub decoder: Decoder,
    pub denormalize: Denormalize,
}

impl<I> !crate::Op<I> for Decode {}

impl<'s, I, S, D, O, ScaleState, DecoderState, DenormalizeState, Env: Copy>
    Module<I, Env, &'s mut (ScaleState, (DecoderState, DenormalizeState))> for Decode
where
    Scale<guidance::Factor>: Module<I, Env, &'s mut ScaleState, Output = S>,
    Decoder: for<'a> Module<&'a S, Env, &'s mut DecoderState, Output = D>,
    Denormalize: for<'d> Module<&'d D, Env, &'s mut DenormalizeState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (scale, (decoder, denormalize)): &'s mut (ScaleState, (DecoderState, DenormalizeState)),
        input: I,
    ) -> O {
        let scaled = self.scale.forward(&mut *device, env, scale, input);
        let decoded = self.decoder.forward(&mut *device, env, decoder, &scaled);
        self.denormalize.forward(device, env, denormalize, &decoded)
    }
}

/// Three-stage convolutional decoder with a projected four-channel latent.
pub type Decoder = autoencoder::Decoder<
    Channels<3>,
    Channels<IN_CHANNELS>,
    autoencoder::Channels<128>,
    autoencoder::Channels<256>,
    autoencoder::Channels<512>,
    autoencoder::Channels<32>,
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
pub type Step = (([Scalar; 2], guidance::Factor), ddim::Timestep);

axes![Training = 1000];
