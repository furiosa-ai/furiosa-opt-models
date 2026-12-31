//! Spatial KL autoencoders compose encoding, a diagonal posterior, and decoding.
//!
//! - The weights hold for [`Pixels`] of any extent; the defaults are the encoder and decoder of
//!   RGB pixels and four latent channels.

use crate::functional::convolution::image::Image;
use crate::functional::convolution::{Bias, Spatial};
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product;
use crate::modules::convolution::{Convolution, Upsample};
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::{attention, language, linear, residual};
use crate::primitives::{Transport, contramap};
use crate::tensor::memory::Transfer;
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use crate::tensor::{hbm, memory};
use crate::{Module, modules};
use std::marker::PhantomData;

/// Spatial KL autoencoder; defaults use RGB pixels and four-channel latents.
#[expect(
    clippy::large_enum_variant,
    reason = "device memory holds a model in place, behind no box"
)]
pub enum Model<
    I: AxisName = Channels<PIXELS>,
    O: AxisName = Channels<PIXELS>,
    L: AxisName = Channels<LATENTS>,
    Channels0: AxisName = Channels<{ LEVELS[0] }>,
    Channels1: AxisName = Channels<{ LEVELS[1] }>,
    Channels2: AxisName = Channels<{ LEVELS[2] }>,
    G: AxisName = Channels<GROUPS>,
    const ENCODER: usize = { LAYERS - 1 },
    const DECODER: usize = LAYERS,
> {
    /// Both 1×1 latent projections are present.
    Projected(Projected<I, O, L, Channels0, Channels1, Channels2, G, ENCODER, DECODER>),
    /// Neither 1×1 latent projection is present.
    Unprojected(Unprojected<I, O, L, Channels0, Channels1, Channels2, G, ENCODER, DECODER>),
}

/// An image the autoencoder encodes, or decodes to.
pub type Pixels<Height, Width> = Image<Channels<PIXELS>, Height, Width>;

/// Autoencoder with `quant_conv` and `post_quant_conv` around the latent posterior.
pub type Projected<I, O, L, Channels0, Channels1, Channels2, G, const E: usize, const D: usize> =
    AutoencoderKL<
        Encoder<I, L, Channels0, Channels1, Channels2, G, E>,
        Posterior,
        Decoder<O, L, Channels0, Channels1, Channels2, G, D>,
    >;

/// Encoder body followed by the checkpoint's 1×1 moment projection.
pub type Encoder<I, L, Channels0, Channels1, Channels2, G, const N: usize> = ProjectedEncoder<
    EncoderBody<I, L, Channels0, Channels1, Channels2, G, N>,
    Convolution<Spatial<Moments<L>, Moments<L>, Point>, Bias<Moments<L>, m![1]>>,
>;

/// Convolutional encoder producing paired mean and log-variance channels.
pub type EncoderBody<I, L, Channels0, Channels1, Channels2, G, const N: usize> = VaeEncoder<
    Convolution<Spatial<I, Channels0, Kernel>, Bias<Channels0, m![1]>>,
    Down<Channels0, G, N>,
    DownTransition<Channels0, Channels1, G, N>,
    DownTransition<Channels1, Channels2, G, N>,
    Stack<Channels2, G, N>,
    Residual<Channels2, Channels2, G>,
    Attention<Channels2, G>,
    Head<Channels2, Moments<L>, G>,
>;

type Down<C, G, const N: usize> = VaeStage<
    Residual<C, C, G>,
    Residual<C, C, G>,
    Convolution<Spatial<C, C, Kernel>, Bias<C, m![1]>, 2>,
    N,
>;

pub type Residual<I, O, G, A = Add> = residual::Residual<
    Norm<I, G>,
    Activated<
        Silu,
        Branch<
            Convolution<Spatial<I, O, Kernel>, Bias<O, m![1]>>,
            Norm<O, G>,
            Silu,
            Convolution<Spatial<O, O, Kernel>, Bias<O, m![1]>>,
        >,
    >,
    A,
>;

pub type Norm<C, G> = GroupNorm<C, G>;

type DownTransition<I, O, G, const N: usize> = VaeStage<
    Projection<I, O, G>,
    Residual<O, O, G>,
    Convolution<Spatial<O, O, Kernel>, Bias<O, m![1]>, 2>,
    N,
>;

type Projection<I, O, G> =
    Residual<I, O, G, Shortcut<Convolution<Spatial<I, O, Point>, Bias<O, m![1]>>, Add>>;

pub type Stack<C, G, const N: usize> = Widening<Residual<C, C, G>, Residual<C, C, G>, N>;

pub type Attention<C, G> = VaeAttention<
    Norm<C, G>,
    modules::attention::Projection<Linear<C>>,
    dot_product::DotProduct<PhantomData<Point>, Scalar<f32>>,
    Linear<C>,
    Add,
    Flatten,
    Restore,
>;

pub type Linear<C> = linear::Linear<
    HbmTensor<f32, m![1], m![{ Symbol<Outputs<C>> }, { Symbol<Inputs<C>> }]>,
    [HbmTensor<f32, m![1], m![{ Symbol<Outputs<C>> }]>; 1],
>;

pub type Head<I, O, G> =
    VaeHead<Norm<I, G>, Silu, Convolution<Spatial<I, O, Kernel>, Bias<O, m![1]>>>;

/// Diagonal Gaussian posterior supporting its mode or caller-supplied sampling noise.
pub type Posterior = Diagonal<Mode, Sample>;

/// Decoder body preceded by the checkpoint's 1×1 latent projection.
pub type Decoder<O, L, Channels0, Channels1, Channels2, G, const N: usize> = ProjectedDecoder<
    Convolution<Spatial<L, L, Point>, Bias<L, m![1]>>,
    DecoderBody<O, L, Channels0, Channels1, Channels2, G, N>,
>;

/// Convolutional decoder expanding spatial latents to output pixels.
pub type DecoderBody<O, L, Channels0, Channels1, Channels2, G, const N: usize> = VaeDecoder<
    Convolution<Spatial<L, Channels2, Kernel>, Bias<Channels2, m![1]>>,
    Residual<Channels2, Channels2, G>,
    Attention<Channels2, G>,
    Stage<Stack<Channels2, G, N>, Up<Channels2>>,
    Stage<Stack<Channels2, G, N>, Up<Channels2>>,
    Stage<Transition<Channels2, Channels1, G, N>, Up<Channels1>>,
    Transition<Channels1, Channels0, G, N>,
    Head<Channels0, O, G>,
>;

type Up<C> = UpsampleConv<Upsample, Convolution<Spatial<C, C, Kernel>, Bias<C, m![1]>>>;

pub type Transition<I, O, G, const N: usize> = Widening<Projection<I, O, G>, Residual<O, O, G>, N>;

/// Autoencoder using moments and latents directly, with no 1×1 latent projections.
pub type Unprojected<I, O, L, Channels0, Channels1, Channels2, G, const E: usize, const D: usize> =
    AutoencoderKL<
        UnprojectedEncoder<EncoderBody<I, L, Channels0, Channels1, Channels2, G, E>>,
        Posterior,
        UnprojectedDecoder<DecoderBody<O, L, Channels0, Channels1, Channels2, G, D>>,
    >;

/// Channel count of a spatial image or latent tensor.
#[derive(Clone, Debug)]
pub struct Channels<const N: usize>;

impl<const N: usize> AxisName for Channels<N> {
    const NAME: Ident = Ident::new("Channels");
    const SIZE: usize = N;
}

/// Spatial height in pixels or latent rows.
#[derive(Clone, Debug)]
pub struct Height<const N: usize>;

impl<const N: usize> AxisName for Height<N> {
    const NAME: Ident = Ident::new("Height");
    const SIZE: usize = N;
}

/// Spatial width in pixels or latent columns.
#[derive(Clone, Debug)]
pub struct Width<const N: usize>;

impl<const N: usize> AxisName for Width<N> {
    const NAME: Ident = Ident::new("Width");
    const SIZE: usize = N;
}

pub type Kernel = Channels<3>;
type Point = Channels<1>;

/// Channels of a pixel: `in_channels` and `out_channels`.
const PIXELS: usize = 3;

/// Channels of a latent: `latent_channels`.
const LATENTS: usize = 4;

/// Feature channels of each resolution level, the last two alike: `block_out_channels`.
const LEVELS: [usize; 4] = [128, 256, 512, 512];

/// Residual blocks of an encoder level, one fewer than a decoder level's: `layers_per_block`.
const LAYERS: usize = 2;

/// Groups of every group norm: `norm_num_groups`.
const GROUPS: usize = 32;

/// Encoder body followed by a 1×1 moment projection.
#[derive(Clone, DeviceSend)]
pub struct ProjectedEncoder<Body, Projection> {
    pub body: Body,
    pub projection: Projection,
}

impl<I, Y, O, Body, Projection> Module<I> for ProjectedEncoder<Body, Projection>
where
    Body: Module<I, Output = Y>,
    Projection: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.body.forward(&mut *device, input);
        self.projection.forward(device, &hidden)
    }
}

/// 1×1 latent projection followed by a decoder body.
#[derive(Clone, DeviceSend)]
pub struct ProjectedDecoder<Projection, Body> {
    pub projection: Projection,
    pub body: Body,
}

impl<I, Y, O, Projection, Body> Module<I> for ProjectedDecoder<Projection, Body>
where
    Projection: Module<I, Output = Y>,
    Body: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.projection.forward(&mut *device, input);
        self.body.forward(device, &hidden)
    }
}

/// Encoder body without a 1×1 moment projection.
#[derive(Clone, DeviceSend)]
pub struct UnprojectedEncoder<Body>(pub Body);

impl<I, O, Body> Module<I> for UnprojectedEncoder<Body>
where
    Body: Module<I, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        self.0.forward(device, input)
    }
}

/// Decoder body without a 1×1 latent projection.
#[derive(Clone, DeviceSend)]
pub struct UnprojectedDecoder<Body>(pub Body);

impl<I, O, Body> Module<I> for UnprojectedDecoder<Body>
where
    Body: Module<I, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        self.0.forward(device, input)
    }
}

/// Leading normalization and activation feeding a convolutional residual branch.
#[derive(Clone, DeviceSend)]
pub struct Activated<Activation, Branch> {
    pub activation: Activation,
    pub branch: Branch,
}

impl<I, Z, O, Activation, Branch> Module<I> for Activated<Activation, Branch>
where
    Activation: Module<I, Output = Z>,
    Branch: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.activation.forward(&mut *device, input);
        self.branch.forward(device, &hidden)
    }
}

/// Spatial upsampling followed by a refinement convolution.
#[derive(Clone, DeviceSend)]
pub struct UpsampleConv<Upsample, Convolution> {
    pub upsample: Upsample,
    pub convolution: Convolution,
}

impl<I, Y, O, Upsample, Convolution> Module<I> for UpsampleConv<Upsample, Convolution>
where
    Upsample: Module<I, Output = Y>,
    Convolution: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.upsample.forward(&mut *device, input);
        self.convolution.forward(device, &hidden)
    }
}

/// Lends flattened spatial rows by reference to full self-attention.
#[derive(Clone, DeviceSend)]
pub struct SpatialAttention<Attention>(pub Attention);

impl<X, O, Attention> Module<X> for SpatialAttention<Attention>
where
    Attention: for<'x> Module<&'x X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: X) -> O {
        self.0.forward(device, &input)
    }
}

/// Normalized spatial attention with a residual sum.
pub(crate) type VaeAttention<Norm, Qkv, Attend, Project, Add, Flatten = (), Restore = ()> =
    residual::Residual<
        Norm,
        Reshaped<
            Flatten,
            SpatialAttention<attention::Attention<Qkv, Identity, Attend, Project, "out_proj">>,
            Restore,
        >,
        Add,
    >;

/// Two residual blocks surrounding one attention block.
#[derive(Clone, DeviceSend)]
pub struct VaeMiddle<Residual, Attention> {
    pub first: Residual,
    pub attention: Attention,
    pub second: Residual,
}

impl<I, Y, Z, O, Residual, Attention> Module<I> for VaeMiddle<Residual, Attention>
where
    Residual: Module<I, Output = Y> + for<'z> Module<&'z Z, Output = O>,
    Attention: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let hidden = self.attention.forward(&mut *device, &hidden);
        self.second.forward(device, &hidden)
    }
}

/// Normalization and activation followed by the output convolution.
#[derive(Clone, DeviceSend)]
pub struct VaeHead<Norm, Activation, Convolution> {
    pub norm: Norm,
    pub activation: Activation,
    pub convolution: Convolution,
}

impl<I, Y, Z, O, Norm, Activation, Convolution> Module<I> for VaeHead<Norm, Activation, Convolution>
where
    Norm: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = Z>,
    Convolution: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.norm.forward(&mut *device, input);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.convolution.forward(device, &hidden)
    }
}

/// The first residual may change channels; each resampler owns its spatial or temporal history.
pub(crate) type VaeStage<First, Residual, Resample, const REPEATS: usize> =
    Stage<Widening<First, Residual, REPEATS>, Resample>;

/// Four resolution levels retain distinct channel, extent and history types; each stage takes the
/// output of the stage before it, and the head reads the middle's.
#[derive(Clone, DeviceSend)]
pub struct VaeEncoder<Stem, Down0, Down1, Down2, Last, Residual, Attention, Head> {
    pub stem: Stem,
    pub down0: Down0,
    pub down1: Down1,
    pub down2: Down2,
    pub last: Last,
    pub middle: VaeMiddle<Residual, Attention>,
    pub head: Head,
}

impl<I, Y0, Y1, Y2, Y3, Y4, Y5, O, Stem, Down0, Down1, Down2, Last, Residual, Attention, Head>
    Module<I> for VaeEncoder<Stem, Down0, Down1, Down2, Last, Residual, Attention, Head>
where
    Stem: Module<I, Output = Y0>,
    Down0: for<'y> Module<&'y Y0, Output = Y1>,
    Down1: for<'y> Module<&'y Y1, Output = Y2>,
    Down2: for<'y> Module<&'y Y2, Output = Y3>,
    Last: for<'y> Module<&'y Y3, Output = Y4>,
    VaeMiddle<Residual, Attention>: for<'y> Module<&'y Y4, Output = Y5>,
    Head: for<'y> Module<&'y Y5, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.stem.forward(&mut *device, input);
        let hidden = self.down0.forward(&mut *device, &hidden);
        let hidden = self.down1.forward(&mut *device, &hidden);
        let hidden = self.down2.forward(&mut *device, &hidden);
        let hidden = self.last.forward(&mut *device, &hidden);
        let hidden = self.middle.forward(&mut *device, &hidden);
        self.head.forward(device, &hidden)
    }
}

/// Latent stem and middle blocks followed by four decoding stages and an output head.
#[derive(Clone, DeviceSend)]
pub struct VaeDecoder<Stem, Residual, Attention, Up3, Up2, Up1, Last, Head> {
    pub stem: Stem,
    pub middle: VaeMiddle<Residual, Attention>,
    pub up3: Up3,
    pub up2: Up2,
    pub up1: Up1,
    pub last: Last,
    pub head: Head,
}

impl<I, Y0, Y1, Y2, Y3, Y4, Y5, O, Stem, Residual, Attention, Up3, Up2, Up1, Last, Head> Module<I>
    for VaeDecoder<Stem, Residual, Attention, Up3, Up2, Up1, Last, Head>
where
    Stem: Module<I, Output = Y0>,
    VaeMiddle<Residual, Attention>: for<'y> Module<&'y Y0, Output = Y1>,
    Up3: for<'y> Module<&'y Y1, Output = Y2>,
    Up2: for<'y> Module<&'y Y2, Output = Y3>,
    Up1: for<'y> Module<&'y Y3, Output = Y4>,
    Last: for<'y> Module<&'y Y4, Output = Y5>,
    Head: for<'y> Module<&'y Y5, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.stem.forward(&mut *device, input);
        let hidden = self.middle.forward(&mut *device, &hidden);
        let hidden = self.up3.forward(&mut *device, &hidden);
        let hidden = self.up2.forward(&mut *device, &hidden);
        let hidden = self.up1.forward(&mut *device, &hidden);
        let hidden = self.last.forward(&mut *device, &hidden);
        self.head.forward(device, &hidden)
    }
}

/// Source: Diffusers `src/diffusers/models/autoencoders/autoencoder_kl.py`.
/// Encoder features parameterize a posterior whose latent is passed to the decoder.
pub type AutoencoderKL<Encoder, Posterior, Decoder> =
    language::Readout<language::Pooler<Encoder, Posterior>, Decoder>;

/// A diagonal Gaussian: its mode without a noise operand, a sample with one.
#[derive(Clone, DeviceSend)]
pub struct Diagonal<Mode, Sample> {
    pub mode: Mode,
    pub sample: Sample,
}

impl<X, Y, Mode, Sample> Module<(&X, &())> for Diagonal<Mode, Sample>
where
    Mode: for<'x> Module<&'x X, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, (parameters, ()): (&X, &())) -> Y {
        self.mode.forward(device, parameters)
    }
}

impl<X, N, Y, Mode, Sample> Module<(&X, &(N,))> for Diagonal<Mode, Sample>
where
    Sample: for<'x, 'n> Module<(&'x X, &'n N), Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, (parameters, (noise,)): (&X, &(N,))) -> Y {
        self.sample.forward(device, (parameters, noise))
    }
}

/// Sample `mean + exp(0.5 * clamp(log_variance, -30, 20)) * noise` in f32.
#[derive(DeviceSend)]
pub struct Sample;

/// Channels containing the mean followed by the log-variance.
#[derive(Clone, Debug)]
pub struct Moments<Channels>(PhantomData<Channels>);

impl<Channels: AxisName> AxisName for Moments<Channels> {
    const NAME: Ident = Ident::new("Moments");
    const SIZE: usize = 2 * Channels::SIZE;
}

/// Channel-first mean and log-variance images.
pub type Input<C, H, W> = HbmTensor<f32, m![1], m![{ Symbol<Moments<C>> }, H, W]>;

/// Channel-first latent image with one channel per Gaussian variable.
pub type Latent<C, H, W> = HbmTensor<f32, m![1], m![C, H, W]>;

type Mean<C> = Padding<m![{ Symbol<Moments<C>> } % C], m![{ Symbol<Moments<C>> }]>;

/// Return the mean channels of the Gaussian moments.
#[derive(DeviceSend)]
pub struct Mode;

impl<C: AxisName, H: AxisName, W: AxisName> Module<&Input<C, H, W>> for Mode {
    type Output = Latent<C, H, W>;

    fn forward(&self, device: &mut Device, parameters: &Input<C, H, W>) -> Self::Output {
        let mean = parameters
            .view()
            .tile::<m![{ Symbol<Moments<C>> } / C], 1, m![{ Mean<C> }, H, W]>(0);
        let mut output = hbm::<f32, m![1], m![{ Symbol<Moments<C>> } % C, H, W]>();
        contramap::<_, { Transport::Tdma }, (), _>(device, (mean, output.view_mut()));
        // Relabel the copied channel half after its original buffer extent is removed.
        // SAFETY: the copied half holds `C` channels in order.
        unsafe { output.reshape::<m![1], m![C, H, W]>() }
    }
}

/// Convert CHW storage into spatial rows of channels, retaining the image-shape witness.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Flatten;

/// Convert spatial rows of channels back into CHW storage using the image-shape witness.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Restore;

impl<C: AxisName, H: AxisName, W: AxisName> Module<&Image<C, H, W>> for Flatten {
    type Output = (
        memory::Rows<f32, crate::functional::convolution::Pixels<H, W>, C>,
        PhantomData<(H, W)>,
    );

    fn forward(&self, _: &mut Device, _: &Image<C, H, W>) -> Self::Output {
        todo!("NPU transpose from CHW to row-major spatial positions and channels")
    }
}

impl<C: AxisName, H: AxisName, W: AxisName>
    Module<(
        &memory::Rows<f32, crate::functional::convolution::Pixels<H, W>, C>,
        PhantomData<(H, W)>,
    )> for Restore
{
    type Output = Image<C, H, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &memory::Rows<f32, crate::functional::convolution::Pixels<H, W>, C>,
            PhantomData<(H, W)>,
        ),
    ) -> Self::Output {
        todo!("NPU transpose from row-major spatial positions and channels to CHW")
    }
}

/// Adds the branch output to a projection of the input.
#[derive(DeviceSend, Transfer)]
pub struct Shortcut<Project, Add>(pub Project, pub Add);

impl<X, Y, Z, O, Project, Add> Module<(&X, &Y)> for Shortcut<Project, Add>
where
    Project: for<'x> Module<&'x X, Output = Z>,
    Add: for<'z, 'y> Module<(&'z Z, &'y Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, branch): (&X, &Y)) -> O {
        let shortcut = self.0.forward(&mut *device, input);
        self.1.forward(device, (&shortcut, branch))
    }
}

/// Normalize each channel group over its channels and spatial extent with FP32 statistics.
#[derive(DeviceSend)]
pub struct GroupNorm<Channels: AxisName, Groups: AxisName> {
    /// Learned scale per channel.
    pub weight: HbmTensor<f32, m![1], m![Channels]>,
    /// Learned offset per channel.
    pub bias: HbmTensor<f32, m![1], m![Channels]>,
    /// Device-resident scalar added to each group's variance.
    pub epsilon: HbmTensor<f32, m![1], m![1]>,
    /// Compile-time channel group count; Channels must divide evenly into Groups.
    pub groups: PhantomData<Groups>,
}

impl<Channels: AxisName, Groups: AxisName, H: AxisName, W: AxisName> Module<&Image<Channels, H, W>>
    for GroupNorm<Channels, Groups>
{
    type Output = Image<Channels, H, W>;

    fn forward(&self, _: &mut Device, _: &Image<Channels, H, W>) -> Self::Output {
        const { assert!(Groups::SIZE > 0 && Channels::SIZE % Groups::SIZE == 0) };
        todo!(
            "NPU group normalization with FP32 statistics over each channel group and its spatial extent"
        )
    }
}

// # Stages of a resolution

/// A residual block's branch: first layer, norm, activation, then second layer.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Branch<First, Norm, Activation, Second> {
    pub first: First,
    pub norm: Norm,
    pub activation: Activation,
    pub second: Second,
}

impl<I, Y, Z, W, O, First, Norm, Activation, Second> Module<I>
    for Branch<First, Norm, Activation, Second>
where
    First: Module<I, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
    Activation: for<'z> Module<&'z Z, Output = W>,
    Second: for<'w> Module<&'w W, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.first.forward(&mut *device, input);
        let hidden = self.norm.forward(&mut *device, &hidden);
        let hidden = self.activation.forward(&mut *device, &hidden);
        self.second.forward(device, &hidden)
    }
}

/// A resolution stage may change both the tensor type and its spatial or temporal extent.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Stage<Layers, Resample> {
    pub layers: Layers,
    pub resample: Resample,
}

impl<Args, Y, O, Layers, Resample> Module<Args> for Stage<Layers, Resample>
where
    Layers: Module<Args, Output = Y>,
    Resample: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.layers.forward(&mut *device, args);
        self.resample.forward(device, &hidden)
    }
}

/// Applies a channel-changing first layer, then `REPEATS` layers at the new width.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Widening<First, Layer, const REPEATS: usize> {
    #[transfer(flatten)]
    pub first: First,
    pub layers: [Layer; REPEATS],
}

impl<X, Y, First, Layer, const REPEATS: usize> Module<&X> for Widening<First, Layer, REPEATS>
where
    First: for<'x> Module<&'x X, Output = Y>,
    Layer: for<'y> Module<&'y Y, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: &X) -> Y {
        let mut hidden = self.first.forward(&mut *device, input);
        #[unroll]
        for index in 0..REPEATS {
            hidden = self.layers[index].forward(&mut *device, &hidden);
        }
        hidden
    }
}

impl<'s, X, Y, FirstState, LayerState, First, Layer, const REPEATS: usize, Env: Copy>
    Module<(X, Env, &'s mut (FirstState, [LayerState; REPEATS]))>
    for Widening<First, Layer, REPEATS>
where
    First: Module<(X, Env, &'s mut FirstState), Output = Y>,
    Layer: Module<(Y, Env, &'s mut LayerState), Output = Y>,
{
    type Output = Y;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, (first, layers)): (X, Env, &'s mut (FirstState, [LayerState; REPEATS])),
    ) -> Y {
        let hidden = self.first.forward(&mut *device, (input, env, first));
        self.layers.forward(device, (hidden, env, layers))
    }
}

/// Projects the input into the body's layout, runs the body and restores the input's shape.
#[derive(DeviceSend)]
pub struct Reshaped<Project, Body, Restore> {
    pub project: Project,
    pub body: Body,
    pub restore: Restore,
}

impl<X, Y, Z, S, O, Project, Body, Restore> Module<&X> for Reshaped<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<Y, Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &X) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, hidden);
        self.restore.forward(device, (&hidden, shape))
    }
}

/// The body takes the projected rows; the state is its slot.
impl<X, Y, Z, S, O, BodyState, Project, Body, Restore, Env> Module<(&X, Env, BodyState)>
    for Reshaped<Project, Body, Restore>
where
    Project: for<'x> Module<&'x X, Output = (Y, S)>,
    Body: Module<(Y, Env, BodyState), Output = Z>,
    Restore: for<'z> Module<(&'z Z, S), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env, state): (&X, Env, BodyState)) -> O {
        let (hidden, shape) = self.project.forward(&mut *device, input);
        let hidden = self.body.forward(&mut *device, (hidden, env, state));
        self.restore.forward(device, (&hidden, shape))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{DEVICE, forward};
    use furiosa_opt_std::prelude::launch;

    axes![Channels = 4, Height = 2, Width = 8];

    /// The mode of a diagonal Gaussian is its mean: the first half of the moment channels, as
    /// Diffusers' `DiagonalGaussianDistribution.mode()` returns it.
    #[tokio::test(flavor = "current_thread")]
    async fn returns_mean_channels() {
        type C = Channels;
        type H = Height;
        type W = Width;
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(forward.topology());
        let mean: Vec<_> = (0..C::SIZE * H::SIZE * W::SIZE)
            .map(|index| index as f32 / 8.0 - 3.0)
            .collect();
        let parameters = HostTensor::<f32, m![{ Symbol<Moments<C>> }, H, W]>::from_vec(
            mean.iter()
                .copied()
                .chain((0..C::SIZE * H::SIZE * W::SIZE).map(|index| -1000.0 - index as f32))
                .collect::<Vec<_>>(),
        );
        let parameters: Input<C, H, W> = parameters.to_hbm(&mut device.pdma).await.unwrap();
        let result = launch(forward, (&mut device, &Mode, &parameters))
            .await
            .unwrap();
        let result: HostTensor<f32, m![C, H, W]> = result.to_host(&mut device.pdma).await.unwrap();
        let actual = result.into_vec();
        assert_eq!(actual, mean);
    }
}
