//! Spatial KL autoencoders compose encoding, a diagonal posterior, and decoding; the KL
//! autoencoder by published size is `KL<Size<"256">, f32, Parallel<1>, X>`.
//!
//! - A size is the sample size it compiles; its [`Geometry`] holds the sample's extent. Every size
//!   has the one encoder and decoder of RGB pixels and four latent channels.

use crate::Module;
pub use crate::models::ScalarTensor;
use crate::modules::gaussian::Mode;
pub use crate::modules::gaussian::Moments;
use crate::modules::gaussian::{self, Sample};
use crate::modules::{self, convolution, residual};
use crate::modules::{attention::Full, language};
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention;
use crate::ops::functional::convolution::{Bias, Convolution, Flatten, Restore, Spatial, Upsample};
use crate::ops::functional::linear::Coefficients;
use crate::ops::functional::normalization::GroupNorm;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Spatial KL autoencoder; defaults use RGB pixels and four-channel latents.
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

/// The input's norm and activation are composite, so they lead the branch: a residual's norm place
/// holds one norm.
pub type Residual<I, O, G, A = Add> = residual::Unnormed<
    ResidualBranch<
        Norm<I, G>,
        Silu,
        convolution::Branch<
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
    Residual<I, O, G, residual::Shortcut<Convolution<Spatial<I, O, Point>, Bias<O, m![1]>>, Add>>;

pub type Stack<C, G, const N: usize> = convolution::Stack<Residual<C, C, G>, Residual<C, C, G>, N>;

pub type Attention<C, G> = VaeAttention<
    Norm<C, G>,
    modules::attention::Projection<Linear<C>>,
    attention::Attention<PhantomData<Point>, ScalarTensor>,
    Linear<C>,
    Add,
    Flatten,
    Restore,
>;

pub type Linear<C> = Coefficients<f32, C, C, 1>;

pub type Head<I, O, G> =
    VaeHead<Norm<I, G>, Silu, Convolution<Spatial<I, O, Kernel>, Bias<O, m![1]>>>;

/// Diagonal Gaussian posterior supporting its mode or caller-supplied sampling noise.
pub type Posterior = gaussian::Diagonal<Mode, Sample>;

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
    convolution::Stage<Stack<Channels2, G, N>, Up<Channels2>>,
    convolution::Stage<Stack<Channels2, G, N>, Up<Channels2>>,
    convolution::Stage<Transition<Channels2, Channels1, G, N>, Up<Channels1>>,
    Transition<Channels1, Channels0, G, N>,
    Head<Channels0, O, G>,
>;

type Up<C> = UpsampleConv<Upsample, Convolution<Spatial<C, C, Kernel>, Bias<C, m![1]>>>;

pub type Transition<I, O, G, const N: usize> =
    convolution::Stack<Projection<I, O, G>, Residual<O, O, G>, N>;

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

/// A published KL autoencoder size, by the sample size it compiles.
pub struct Size<const N: &'static str>;

/// What a KL autoencoder size fixes beyond the encoder and decoder every size shares.
pub trait Geometry {
    /// Rows of a sample: `sample_size`.
    type Height: AxisName;
    /// Columns of a sample: `sample_size`.
    type Width: AxisName;

    /// The size's spelling, as `"256"`.
    const SIZE: &'static str;
}

impl Geometry for Size<"256"> {
    type Height = Height<256>;
    type Width = Width<256>;

    const SIZE: &'static str = "256";
}

impl Geometry for Size<"512"> {
    type Height = Height<512>;
    type Width = Width<512>;

    const SIZE: &'static str = "512";
}

impl Geometry for Size<"1024"> {
    type Height = Height<1024>;
    type Width = Width<1024>;

    const SIZE: &'static str = "1024";
}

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
pub struct ResidualBranch<Norm, Activation, Branch> {
    pub norm: Norm,
    pub activation: Activation,
    pub branch: Branch,
}

impl<I, Y, Z, O, Norm, Activation, Branch> Module<I> for ResidualBranch<Norm, Activation, Branch>
where
    Norm: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = Z>,
    Branch: for<'z> Module<&'z Z, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let hidden = self.norm.forward(&mut *device, input);
        let hidden = self.activation.forward(&mut *device, &hidden);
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
    convolution::Attention<
        Norm,
        Flatten,
        SpatialAttention<Full<Qkv, Attend, Project>>,
        Restore,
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
    convolution::Stage<convolution::Stack<First, Residual, REPEATS>, Resample>;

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
