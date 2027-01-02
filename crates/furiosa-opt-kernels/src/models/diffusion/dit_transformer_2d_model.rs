//! DiT: class-conditioned latent prediction, and the decoder of its latents.
//!
//! The caller owns the sampling loop: its noise, its timestep schedule and its guidance.

use crate::Module;
use crate::functional::convolution::Double;
use crate::functional::convolution::image::{Grid, Image};
use crate::functional::elementwise::lerp::Weight;
use crate::functional::elementwise::mul;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::models::diffusion::{self as family, Split, Unpatch, autoencoder_kl};
use crate::modules::activation::{NewGelu, Silu};
use crate::modules::attention::dot_product;
use crate::modules::diffusion::AdaptiveNorm;
use crate::modules::elementwise::Add;
use crate::modules::vision::Patch;
use crate::modules::{attention, diffusion, feedforward, language, linear};
pub use crate::tensor::layout::Single;
use crate::tensor::memory::Transfer;
use crate::tensor::prelude::*;
use crate::tensor::scalar::{Float, Repeated, Scalar};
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
        m![
            { Symbol<Height<SAMPLE_SIZE>> } % ({ Symbol<Height<PATCH_SIZE>> }),
            { Symbol<Columns<SAMPLE_SIZE>> } % ({ Symbol<Columns<PATCH_SIZE>> }),
            { Symbol<Channels<OUT_CHANNELS>> }
        ],
    >,
}

type Embedding = Summed<
    Patch<Channels<IN_CHANNELS>, Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    SinCos<Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    Add,
>;

/// Adds a separately embedded condition to the input embedding.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Summed<Embedding, Condition, Add> {
    pub embedding: Embedding,
    pub condition: Condition,
    pub add: Add,
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<&(I, J)> for Summed<Embedding, Condition, Add>
where
    Embedding: for<'x> Module<&'x I, Output = X>,
    Condition: for<'x> Module<&'x J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, condition): &(I, J)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, condition);
        self.add.forward(device, (&hidden, &condition))
    }
}

impl<I, J, X, Y, O, Embedding, Condition, Add> Module<(I, J)> for Summed<Embedding, Condition, Add>
where
    Embedding: Module<I, Output = X>,
    Condition: Module<J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, context): (I, J)) -> Self::Output {
        let hidden = self.embedding.forward(&mut *device, input);
        let condition = self.condition.forward(&mut *device, context);
        self.add.forward(device, (&hidden, &condition))
    }
}

/// Modulates pre-norm attention and feed-forward residuals from a shared condition; `norm` is the
/// attention's, `feedforward_norm` the feed-forward's.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm = Norm> {
    pub modulation: Modulation,
    pub attention: Attention,
    pub feedforward: FeedForward,
    pub norm: Norm,
    pub feedforward_norm: FeedForwardNorm,
    #[transfer(flatten)]
    pub gate: Gate,
}

impl<'e, X, E, M, G, Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
    Module<(X, &'e E)> for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
where
    Modulation: Module<&'e E, Output = ((M, G), (M, G))>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    FeedForwardNorm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Attention: for<'a> Module<&'a X, Output = X>,
    FeedForward: for<'x> Module<&'x X, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(&self, device: &mut Device, (hidden, condition): (X, &'e E)) -> X {
        let ((attention_norm, attention_gate), (feedforward_norm, feedforward_gate)) =
            self.modulation.forward(&mut *device, condition);
        let normalized = self.norm.forward(&mut *device, (&hidden, &attention_norm));
        let branch = self.attention.forward(&mut *device, &normalized);
        let hidden = (self.gate).forward(&mut *device, (&hidden, &branch, &attention_gate));
        let normalized =
            (self.feedforward_norm).forward(&mut *device, (&hidden, &feedforward_norm));
        let branch = self.feedforward.forward(&mut *device, &normalized);
        self.gate
            .forward(device, (&hidden, &branch, &feedforward_gate))
    }
}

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

pub type Layer = Adaptive<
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

pub type Conditioning = Summed<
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
    dot_product::DotProduct<PhantomData<Heads>, Scalar<f32>>,
    Linear<Hidden, Hidden>,
    "out_proj",
>;

type Head = family::Head<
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

// # Decoding

/// Reverses latent scaling, decodes RGB, and clips pixels to [0, 1].
#[derive(DeviceSend)]
pub struct Decode {
    pub scale: Weight,
    pub decoder: Decoder,
}

impl<D: Float, S: Cells, Out: Cells> Module<&HbmTensor<D, m![1], S>> for Decode
where
    Decoder: for<'a> Module<&'a HbmTensor<D, m![1], S>, Output = HbmTensor<f32, m![1], Out>>,
{
    type Output = HbmTensor<f32, m![1], Out>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, m![1], S>) -> Self::Output {
        let scaled = mul(&mut *device, (input, Repeated(&self.scale)));
        let decoded = self.decoder.forward(&mut *device, &scaled);
        family::denormalize(device, &decoded)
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

type Expanded<A> = Double<Double<Double<A>>>;

/// RGB image after three spatial upsampling stages.
pub type PixelShape = m![
    {Symbol<Channels<3>>},
    {Symbol<Expanded<Height<SAMPLE_SIZE>>>},
    {Symbol<Expanded<Columns<SAMPLE_SIZE>>>}
];

/// RGB samples rescaled and clipped to [0, 1].
pub type Pixels = HbmTensor<f32, m![1], PixelShape>;
