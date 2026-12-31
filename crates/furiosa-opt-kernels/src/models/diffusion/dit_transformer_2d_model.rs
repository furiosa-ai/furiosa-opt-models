//! DiT: class-conditioned latent prediction assembled into one device entry.
//!
//! Generation is class-conditioned DDIM; noise and the complete timestep schedule are caller inputs.

use crate::Module;
use crate::functional::convolution::Double;
use crate::functional::convolution::image::{Grid, Image};
use crate::functional::elementwise::lerp::Weight;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::models::diffusion::autoencoder_kl;
use crate::modules::activation::{NewGelu, Silu};
use crate::modules::attention::dot_product;
use crate::modules::diffusion::{AdaptiveNorm, Values, guidance};
use crate::modules::elementwise::{Add, Denormalize, Scale};
use crate::modules::identity::Identity;
use crate::modules::image::Unpatch;
use crate::modules::shape::Split;
use crate::modules::vision::Patch;
use crate::modules::{attention, diffusion, feedforward, language, linear};
pub use crate::tensor::layout::Single;
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

/// Class-conditioned latent predictor with separate noise and variance channels.
#[derive(DeviceSend)]
pub struct Transformer2DModel {
    /// Patch projection plus spatial position embedding.
    pub embedding: Embedding,
    /// Adaptive-normalization transformer layers.
    pub layers: [Layer; LAYERS],
    /// Conditioning-modulated projection to patch predictions.
    pub head: Head,
    /// Restores channel, row, column order from patch predictions.
    pub unpatch: Unpatch<
        Channels<OUT_CHANNELS>,
        Height<SAMPLE_SIZE>,
        Columns<SAMPLE_SIZE>,
        Height<PATCH_SIZE>,
        Columns<PATCH_SIZE>,
    >,
}

type Embedding = language::ConditionedEmbedding<
    Patch<Channels<IN_CHANNELS>, Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    SinCos<Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    Add,
>;

/// Two-dimensional sine/cosine patch positions, with half the features per coordinate.
#[derive(DeviceSend)]
pub struct SinCos<Width, PatchHeight, PatchWidth>(
    pub PhantomData<(Width, PatchHeight, PatchWidth)>,
);

impl<Width, PatchHeight, PatchWidth> Default for SinCos<Width, PatchHeight, PatchWidth> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

pub type Layer = diffusion::Adaptive<
    Modulation<Width<6912>, Split<Width<3456>, Width<3456>>>,
    Attention,
    Mlp<Hidden, Width<4608>, Hidden, NewGelu>,
    AdaptiveNorm,
    Add,
>;

/// Conditioning, activation, linear projection and split into adaptive modulation parameters.
#[derive(DeviceSend)]
pub struct Modulation<Packed: AxisName, Split> {
    pub conditioning: Conditioning,
    pub activation: Silu,
    pub projection: Linear<Hidden, Packed>,
    pub split: Split,
}

impl<I, C, A, P, O, Packed: AxisName, Split> Module<I> for Modulation<Packed, Split>
where
    Conditioning: Module<I, Output = C>,
    Silu: for<'c> Module<&'c C, Output = A>,
    Linear<Hidden, Packed>: for<'a> Module<&'a A, Output = P>,
    Split: for<'p> Module<&'p P, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let embedded = self.conditioning.forward(&mut *device, input);
        let activated = self.activation.forward(&mut *device, &embedded);
        let projected = self.projection.forward(&mut *device, &activated);
        self.split.forward(device, &projected)
    }
}

/// Sinusoidal timestep embedding followed by its hidden-width feed-forward projection.
#[derive(DeviceSend)]
pub struct TimeEmbedding {
    pub time: diffusion::Time<Width<256>>,
    pub mlp: Mlp<Width<256>, Hidden, Hidden, Silu>,
}

pub type Conditioning = language::ConditionedEmbedding<
    TimeEmbedding,
    language::Embedding<
        Classes,
        Hidden,
        m![1],
        HbmTensor<f32, m![1], m![Classes, {Symbol<Hidden>}]>,
    >,
    Add,
>;

type Mlp<In, Intermediate, Out, A> =
    feedforward::Mlp<Linear<In, Intermediate>, A, Linear<Intermediate, Out>>;

pub type Linear<In, Out> = linear::Linear<
    HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }, { Symbol<Inputs<In>> }]>,
    [HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }]>; 1],
>;

type Attention = attention::Attention<
    attention::Projection<Linear<Hidden, Hidden>>,
    Identity,
    dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
    Linear<Hidden, Hidden>,
    "out_proj",
>;

type Head = diffusion::Head<
    Modulation<Width<2304>, Split<Hidden, Hidden>>,
    AdaptiveNorm,
    Linear<Hidden, Width<32>>,
>;

/// Four-channel latent image in channel, row, column order.
pub type Sample = Image<Channels<IN_CHANNELS>, Height<SAMPLE_SIZE>, Columns<SAMPLE_SIZE>>;

/// Noise and variance predictions, each occupying four channels.
pub type Prediction = Image<Channels<OUT_CHANNELS>, Height<SAMPLE_SIZE>, Columns<SAMPLE_SIZE>>;

/// Grid of 2×2 patches in a 32×32 latent image.
pub type Patches =
    Grid<Height<SAMPLE_SIZE>, Columns<SAMPLE_SIZE>, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>;

/// Class index, including the unconditional embedding-table entry.
pub type Label = HbmTensor<i32, m![1], m![Single]>;

type Condition = (Scalar<f32>, Label);

/// Latent image and its timestep/class conditioning.
#[derive(DeviceSend)]
pub struct Context {
    /// Current noisy latent image.
    pub sample: Sample,
    /// Training timestep followed by class index.
    pub condition: Condition,
}

impl From<(Sample, Scalar<f32>, Label)> for Context {
    fn from((sample, time, label): (Sample, Scalar<f32>, Label)) -> Self {
        Self {
            sample,
            condition: (time, label),
        }
    }
}

/// Feature width of a token or conditioning vector.
#[derive(Clone, Debug)]
pub struct Width<const N: usize>;

impl<const N: usize> AxisName for Width<N> {
    const NAME: Ident = Ident::new("Width");
    const SIZE: usize = N;
}

/// Spatial row count of a latent image.
#[derive(Clone, Debug)]
pub struct Height<const N: usize>;

impl<const N: usize> AxisName for Height<N> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = N;
}

/// Spatial column count of a latent image.
#[derive(Clone, Debug)]
pub struct Columns<const N: usize>;

impl<const N: usize> AxisName for Columns<N> {
    const NAME: Ident = Ident::new("Columns");
    const SIZE: usize = N;
}

/// Channel count of a latent image or predicted noise and variance.
#[derive(Clone, Debug)]
pub struct Channels<const N: usize>;

impl<const N: usize> AxisName for Channels<N> {
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = N;
}

axes![Classes = 1001, Heads = 16];

/// Features of a row, its heads together: `num_attention_heads * attention_head_dim`.
type Hidden = Width<1152>;

/// Transformer layers: `num_layers`.
const LAYERS: usize = 28;

/// Channels of a latent sample: `in_channels`.
const IN_CHANNELS: usize = 4;

/// Channels of a prediction, its noise then its variance: `out_channels`.
const OUT_CHANNELS: usize = 8;

/// Rows and columns of a latent sample: `sample_size`.
const SAMPLE_SIZE: usize = 32;

/// Rows and columns of a patch: `patch_size`.
const PATCH_SIZE: usize = 2;

// # Generation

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
    diffusion::Sampler<diffusion::Guider<Transformer2DModel, Combination>, Update>,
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
