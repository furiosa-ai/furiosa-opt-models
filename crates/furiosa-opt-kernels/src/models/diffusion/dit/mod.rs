//! DiT, by its published size: class-conditioned latent prediction assembled into one device entry,
//! over a [`Size`], as `Transformer2DModel<Size<"XL-2-256">, f32, Parallel<1>, X>`.
//!
//! - The size fixes every value its compiled transformer holds.
use crate::Module;
use crate::models::Scalar;
use crate::modules::diffusion::{AdaptiveNorm, SplitGates, SplitModulation};
use crate::modules::vision::{Patch, SinCos};
use crate::modules::{attention, diffusion, feedforward, language};
use crate::ops::image::{Grid, Image, Unpatch, Vector};
use crate::ops::{
    self,
    embedding::Lookup,
    linear::Coefficients,
    pointwise::{
        activation::{NewGelu, Silu},
        add::Add,
        gated,
    },
};
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;
use std::{io, marker::PhantomData};

pub use crate::tensor::axis::Single;

pub mod pipeline;

/// Class-conditioned latent predictor with separate noise and variance channels.
#[derive(DeviceSend)]
pub struct Model {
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

impl<T: Borrow<Scalar>, Env: Copy> Module<((&Sample, (&Label, T)), Env, &mut ())> for Model {
    type Output = Prediction;

    fn forward(
        &self,
        device: &mut Device,
        ((sample, (label, time)), _, _): ((&Sample, (&Label, T)), Env, &mut ()),
    ) -> Prediction {
        let condition = ConditioningInput {
            time: time.borrow(),
            label,
        };
        let hidden = self.embedding.forward(&mut *device, (sample, sample));
        let hidden = self
            .layers
            .forward(&mut *device, (hidden, (&condition, ()), &mut [(); LAYERS]));
        let hidden = self.head.forward(&mut *device, (&hidden, &condition));
        self.unpatch.forward(device, &hidden)
    }
}

type Embedding = language::ConditionedEmbedding<
    Patch<Channels<IN_CHANNELS>, Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    SinCos<Hidden, Height<PATCH_SIZE>, Columns<PATCH_SIZE>>,
    Add,
>;

pub type Layer = diffusion::Adaptive<
    Modulation<Width<6912>, SplitGates<Hidden>>,
    Attention,
    Mlp<Hidden, Width<4608>, Hidden, NewGelu>,
    AdaptiveNorm,
    gated::Add,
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

impl<'x> Module<&'x Scalar> for TimeEmbedding {
    type Output = Vector<Hidden>;

    fn forward(&self, device: &mut Device, input: &'x Scalar) -> Vector<Hidden> {
        let embedded = self.time.forward(&mut *device, input);
        self.mlp.forward(device, &embedded)
    }
}

pub type Conditioning = language::ConditionedEmbedding<
    TimeEmbedding,
    Lookup<HbmTensor<f32, m![1], m![Classes, {Symbol<Hidden>}]>>,
    Add,
>;

impl Module<&ConditioningInput<'_>> for Conditioning {
    type Output = Vector<Hidden>;

    fn forward(&self, device: &mut Device, input: &ConditioningInput<'_>) -> Self::Output {
        self.forward(device, (input.time, input.label))
    }
}

type Mlp<In, Intermediate, Out, A> =
    feedforward::Mlp<Linear<In, Intermediate>, A, Linear<Intermediate, Out>>;

pub type Linear<In, Out> = Coefficients<f32, In, Out, 1>;

type Attention = attention::Full<
    attention::Projection<Linear<Hidden, Hidden>>,
    ops::attention::Attention<PhantomData<Heads>, Scalar>,
    Linear<Hidden, Hidden>,
>;

type Head = diffusion::Head<
    Modulation<Width<2304>, SplitModulation<Hidden>>,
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

type Condition = (Scalar, Label);

struct ConditioningInput<'a> {
    time: &'a Scalar,
    label: &'a Label,
}

/// Latent image and its timestep/class conditioning.
#[derive(DeviceSend)]
pub struct Context {
    /// Current noisy latent image.
    pub sample: Sample,
    /// Training timestep followed by class index.
    pub condition: Condition,
}

/// The sample and the condition a launch's context holds, the class label before the time.
impl Module<&mut Context> for Model {
    type Output = Prediction;

    fn forward(&self, device: &mut Device, context: &mut Context) -> Prediction {
        let (time, label) = &context.condition;
        self.forward(device, ((&context.sample, (label, time)), (), &mut ()))
    }
}

impl From<(Sample, Scalar, Label)> for Context {
    fn from((sample, time, label): (Sample, Scalar, Label)) -> Self {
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

/// The feed-forward norm's epsilon, `norm_eps`, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// A published DiT size, by the hub's model name without its family.
pub struct Size<const N: &'static str>;
