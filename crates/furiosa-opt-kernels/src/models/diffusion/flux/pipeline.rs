//! Text-conditioned flow matching with caller-owned noise and sigma schedules.
use super::{AXES, ConditionBatch, Head, Width};
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::functional::convolution::Double;
use crate::functional::convolution::image::ChannelLast;
use crate::functional::convolution::image::{ChannelFirst, Grid, Image, Vector};
use crate::functional::elementwise::lerp::Weight;
use crate::functional::rotary::Phases;
use crate::functional::shape::Sum;
use crate::functional::shape::reshape;
use crate::models::diffusion::autoencoder_kl;
use crate::models::encoder::clip;
use crate::models::encoder_decoder::t5;
use crate::modules::activation::NewGelu;
use crate::modules::diffusion::{self, Values, guidance};
use crate::modules::elementwise::{Denormalize, Scale};
use crate::modules::image::Unpatch;
use crate::tensor::memory::Rows;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// CLIP pooled features, T5 token features and rotary phases condition a guided flow-matching
/// denoiser, whose latents then decode.
/// Source: vLLM-Omni `vllm_omni/diffusion/models/flux/pipeline_flux.py`.
pub type FluxPipeline<const GUIDED: bool> = diffusion::Pipeline<
    ConditionBatch<encode::Model>,
    Prepare,
    diffusion::Sampler<
        diffusion::Guider<predict::Model<GUIDED>, guidance::Combine<SampleShape, SampleShape>>,
        Update,
    >,
    Decode,
>;

/// Pooled text, token text, and coordinate-dependent rotary conditioning.
pub mod encode {
    use super::super::{Encoded, Phases};
    use super::*;

    /// Computes both text representations and their joint rotary phases.
    #[derive(DeviceSend)]
    pub struct Model<Clip = self::Clip, T5 = self::T5, Rotary = rotary::Model> {
        /// Pooled text tower.
        pub clip: Clip,
        /// Token-level text tower.
        pub t5: T5,
        /// Position-phase construction from three-axis coordinates.
        pub rotary: Rotary,
    }

    impl<Clip, T5, Rotary, C, T, R, Text: AxisName, Patches: AxisName> Module<&mut Context<C, T, R>>
        for Model<Clip, T5, Rotary>
    where
        Clip: for<'i> Module<&'i mut C, Output = Vector<Width<768>>>,
        T5: for<'i> Module<&'i mut T, Output = Rows<f32, Text, Width<4096>>>,
        Rotary: for<'x> crate::Module<&'x R, Output = Phases<Patches, Text>>,
    {
        type Output = Condition<Text, Patches>;

        fn forward(&self, device: &mut Device, context: &mut Context<C, T, R>) -> Self::Output {
            let pooled = self.clip.forward(&mut *device, &mut context.clip);
            let tokens = self.t5.forward(&mut *device, &mut context.t5);
            let phases = self.rotary.forward(device, &context.coordinates);
            (Encoded { tokens, pooled }, phases)
        }
    }

    impl<Clip, T5, Rotary, C, T, R, Text: AxisName, Patches: AxisName> Module<Context<C, T, R>>
        for Model<Clip, T5, Rotary>
    where
        Self: for<'i> Module<&'i mut Context<C, T, R>, Output = Condition<Text, Patches>>,
    {
        type Output = Condition<Text, Patches>;

        fn forward(&self, device: &mut Device, mut context: Context<C, T, R>) -> Self::Output {
            self.forward(device, &mut context)
        }
    }

    /// Unprojected pooled text features from the smaller text tower.
    pub type Clip = clip::Encoder<
        clip::Text<Width<49408>, Tokens<77>, Width<768>, Width<3072>, Width<12>, 12>,
        Identity,
    >;

    /// Token-level text features from the gated feed-forward tower.
    pub type T5 = t5::Encoder<
        Width<32128>,
        Width<4096>,
        Width<4096>,
        Width<64>,
        Width<32>,
        t5::Gated<Width<4096>, Width<10240>, NewGelu>,
        24,
    >;

    /// Joint-stream rotary phases derived from three-axis coordinates.
    pub mod rotary {
        use super::*;

        pub type Model = Axial<Head, Width<{ AXES[0] }>, Width<{ AXES[1] }>, Width<{ AXES[2] }>>;
        pub type Output = super::super::super::Phases<Patches, Text>;
    }

    /// Three coordinates per joint row: stream, spatial row, and spatial column.
    pub type Coordinates = HbmTensor<f32, m![1], m![{Symbol<Sum<Text,Patches>>},3]>;

    /// Text operands and byte offset of the selected pooling row.
    pub type ClipInput = (clip::Operands<Width<768>, Tokens<77>, 12>, Offset);

    /// Text operands and coordinates in the same joint row order as attention.
    #[derive(DeviceSend)]
    pub struct Context<C = ClipInput, T = t5::Context<Width<4096>, Text, 24>, R = Coordinates> {
        /// Pooled text inputs and row selection.
        pub clip: C,
        /// Token text inputs and writable layer captures.
        pub t5: T,
        /// Text rows precede image rows; coordinates are (stream, row, column).
        pub coordinates: R,
    }

    /// Token features, pooled vector, and text-then-image rotary phases.
    pub type Output = (
        (Rows<f32, Text, Width<4096>>, Vector<Width<768>>),
        Phases<Patches, Text>,
    );

    /// Text-only conditioning stage, independent of image coordinates.
    pub mod text {
        use super::*;

        pub type Model = (T5, Clip);
        pub type Output = (Rows<f32, Text, Width<4096>>, Vector<Width<768>>);
    }
}

/// Packs each 2×2 latent patch into one feature row.
#[derive(DeviceSend)]
pub struct Prepare(pub Pack<Width<64>, Width<2>, Width<2>, ChannelFirst>);

impl<N, C, O> Module<(N, C)> for Prepare
where
    Pack<Width<64>, Width<2>, Width<2>, ChannelFirst>: for<'n> Module<&'n N, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (noise, _): (N, C)) -> O {
        self.0.forward(device, &noise)
    }
}

/// Latent velocity prediction with learned guidance scaled to training units.
pub mod predict {
    use super::super::Guidance;
    use super::*;

    /// Transformer plus learned-guidance conversion to training-timestep units.
    #[derive(DeviceSend)]
    pub struct Model<const GUIDED: bool> {
        /// Joint text/image latent predictor.
        pub transformer: super::super::FluxTransformer2DModel<Patches, Text, GUIDED>,
        /// Multiplier converting learned guidance into embedding units.
        pub guidance: Scale,
    }

    /// Per-step training time and the learned-guidance value.
    #[derive(DeviceSend)]
    pub struct Context<const GUIDED: bool> {
        /// Training timestep (1000 * sigma); the schedule chooses sigma.
        pub time: Scalar<f32>,
        /// Learned guidance, distinct from classifier-free guidance.
        pub guidance: Guidance<Scalar<f32>, GUIDED>,
    }

    /// Packed latent patches with reusable conditioning and per-step values.
    #[derive(DeviceSend)]
    pub struct Input<const GUIDED: bool> {
        /// Current packed latent patches.
        pub sample: Sample,
        /// Text features and joint rotary phases.
        pub condition: Condition,
        /// Training time and learned guidance for this prediction.
        pub context: Context<GUIDED>,
    }
}

/// Deterministic Euler step of a velocity field along an explicit sigma schedule.
#[derive(DeviceSend)]
pub struct Update;

/// The sigmas a step integrates between.
#[derive(DeviceSend)]
pub struct Timestep {
    pub current: Values<m![1]>,
    pub next: Values<m![1]>,
}

/// Unpacks patches, reverses latent scaling/shift, and decodes clipped RGB pixels.
#[derive(DeviceSend)]
pub struct Decode {
    pub unpatch:
        Unpatch<autoencoder_kl::Channels<16>, Height, Columns, Width<2>, Width<2>, ChannelFirst>,
    pub rescale: Rescale,
    pub decoder: Decoder,
    pub denormalize: Denormalize,
}

impl<I, U, R, D, O> Module<I> for Decode
where
    Unpatch<autoencoder_kl::Channels<16>, Height, Columns, Width<2>, Width<2>, ChannelFirst>:
        Module<I, Output = U>,
    Rescale: for<'u> Module<&'u U, Output = R>,
    Decoder: for<'r> Module<&'r R, Output = D>,
    Denormalize: for<'d> Module<&'d D, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let unpacked = self.unpatch.forward(&mut *device, input);
        let rescaled = self.rescale.forward(&mut *device, &unpacked);
        let decoded = self.decoder.forward(&mut *device, &rescaled);
        self.denormalize.forward(device, &decoded)
    }
}

/// Convolutional decoder of an unprojected sixteen-channel latent.
pub type Decoder = autoencoder_kl::UnprojectedDecoder<
    autoencoder_kl::DecoderBody<
        autoencoder_kl::Channels<3>,
        autoencoder_kl::Channels<16>,
        autoencoder_kl::Channels<128>,
        autoencoder_kl::Channels<256>,
        autoencoder_kl::Channels<512>,
        autoencoder_kl::Channels<32>,
        2,
    >,
>;

/// Row-major grid of 2×2 latent patches.
pub type Patches = Grid<Height, Columns, Width<2>, Width<2>>;

/// Padded token count of the T5 conditioning sequence.
pub type Text = Tokens<512>;

/// Packed patch rows and their 64 features.
pub type SampleShape = m![{Symbol<Patches>}, {Symbol<Width<64>>}];

/// Packed latent patches used by prediction and integration.
pub type Sample = super::Sample<Patches>;

/// Caller-supplied starting noise in channel, row, column order.
pub type Noise = Image<autoencoder_kl::Channels<16>, Height, Columns>;

/// Decoded RGB image clipped to [0, 1].
pub type Pixels = Image<
    autoencoder_kl::Channels<3>,
    Double<Double<Double<Height>>>,
    Double<Double<Double<Columns>>>,
>;

/// Text features paired with rotary phases in text-then-image order.
pub type Condition<T = Text, P = Patches> = (super::Encoded<T>, super::Phases<P, T>);

/// Prediction conditions and classifier-free scale paired with a sigma update.
pub type Step<const GUIDED: bool, const N: usize> =
    (([predict::Context<GUIDED>; N], Weight), Timestep);

/// Rotary base for the three coordinate axes.
pub const THETA: f32 = 10000.0;

/// Apply elementwise `input * scale + shift` with scalar broadcast.
#[derive(DeviceSend)]
pub struct Rescale {
    /// Multiplicative scalar.
    pub scale: HbmTensor<f32, m![1], m![1]>,
    /// Additive scalar.
    pub shift: HbmTensor<f32, m![1], m![1]>,
}

impl<S: M> Module<&HbmTensor<f32, m![1], S>> for Rescale {
    type Output = HbmTensor<f32, m![1], S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], S>) -> Self::Output {
        todo!("NPU elementwise input * scale + shift with scalar broadcast")
    }
}

/// Training timesteps per scheduler sigma or learned-guidance unit.
pub const TIMESTEPS: f32 = 1000.0;

/// Number of token or patch rows in a compiled stage.
#[derive(Clone, Debug)]
pub struct Tokens<const N: usize>;

impl<const N: usize> AxisName for Tokens<N> {
    const NAME: Ident = Ident::new("Tokens");
    const SIZE: usize = N;
}

/// Latent image row count before packing.
pub type Height = autoencoder_kl::Height<64>;

/// Latent image column count before packing.
pub type Columns = autoencoder_kl::Width<64>;

/// Rearrange CHW images into nonoverlapping row-major patches whose payload is packed in `Order`.
#[derive(DeviceSend)]
pub struct Pack<Width, PatchHeight, PatchWidth, Order = ChannelLast>(
    pub PhantomData<(Width, PatchHeight, PatchWidth, Order)>,
);

impl<Width, PatchHeight, PatchWidth, Order> Clone for Pack<Width, PatchHeight, PatchWidth, Order> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Width, PatchHeight, PatchWidth, Order> Copy for Pack<Width, PatchHeight, PatchWidth, Order> {}

impl<
    C: AxisName,
    H: AxisName,
    W: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
> Module<&Image<C, H, W>> for Pack<Width, PatchHeight, PatchWidth, ChannelLast>
{
    type Output = Rows<f32, Grid<H, W, PatchHeight, PatchWidth>, Width>;

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        const { assert!(Width::SIZE == C::SIZE * PatchHeight::SIZE * PatchWidth::SIZE) };
        todo!("NPU CHW to row-major patches; payload is patch-height, patch-width, channel")
    }
}

impl<
    C: AxisName,
    H: AxisName,
    W: AxisName,
    Width: AxisName,
    PatchHeight: AxisName,
    PatchWidth: AxisName,
> Module<&Image<C, H, W>> for Pack<Width, PatchHeight, PatchWidth, ChannelFirst>
{
    type Output = Rows<f32, Grid<H, W, PatchHeight, PatchWidth>, Width>;

    fn forward(&self, device: &mut Device, image: &Image<C, H, W>) -> Self::Output {
        reshape(device, (image, ChannelFirst))
    }
}

/// Independent coordinate axes occupy consecutive pairs of rotary channels.
#[derive(DeviceSend)]
pub struct Axial<Head, First, Second, Third> {
    pub theta: HbmTensor<f32, m![1], m![1]>,
    pub dimensions: PhantomData<(Head, First, Second, Third)>,
}

impl<Head: AxisName, First: AxisName, Second: AxisName, Third: AxisName, R: AxisName>
    Module<&HbmTensor<f32, m![1], m![R, 3]>> for Axial<Head, First, Second, Third>
{
    type Output = Phases<R, Head>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![R, 3]>) -> Self::Output {
        const {
            assert!(
                Head::SIZE == First::SIZE + Second::SIZE + Third::SIZE
                    && First::SIZE % 2 == 0
                    && Second::SIZE % 2 == 0
                    && Third::SIZE % 2 == 0
            );
        }
        todo!(
            "NPU cos/sin of coordinate * theta^(-2*pair/axis_width), concatenated in coordinate order"
        )
    }
}
