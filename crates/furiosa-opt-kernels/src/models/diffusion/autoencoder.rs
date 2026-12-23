//! Spatial KL autoencoders compose encoding, a diagonal posterior, and decoding; the KL
//! autoencoder by published size is `KL<Size<"256">, f32, Parallel<1>, X>`.
//!
//! - A size is the sample size it compiles; its [`Geometry`] holds the sample's extent. Every size
//!   has the one encoder and decoder of RGB pixels and four latent channels.

use crate::Module;
use crate::load::Load;
use crate::models::Family;
pub use crate::models::Scalar;
use crate::modules::gaussian::{self, Sample};
use crate::modules::{self, convolution, residual};
use crate::modules::{attention::Full, language};
use crate::ops::attention;
use crate::ops::gaussian::Mode;
pub use crate::ops::gaussian::Moments;
use crate::ops::{
    convolution::{Bias, Convolution, Flatten, Restore, Spatial, Upsample},
    linear::Coefficients,
    normalization::GroupNorm,
    pointwise::{activation::Silu, add::Add},
};
use crate::tensor::memory::residency::Residency;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData};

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
pub type Residual<I, O, G, A = Add> = residual::Residual<
    (),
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
    attention::Attention<PhantomData<Point>, Scalar>,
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

/// What a KL autoencoder's config declares that its size fixes, and the features the encoder and
/// decoder do not serve.
#[derive(Deserialize)]
pub struct Config {
    sample_size: usize,
    in_channels: usize,
    out_channels: usize,
    latent_channels: usize,
    block_out_channels: Vec<usize>,
    layers_per_block: usize,
    norm_num_groups: usize,
    act_fn: String,
    down_block_types: Vec<String>,
    up_block_types: Vec<String>,
    #[serde(default)]
    mid_block_add_attention: Option<bool>,
    #[serde(default)]
    use_quant_conv: Option<bool>,
    #[serde(default)]
    use_post_quant_conv: Option<bool>,
}

/// A config is of a size when it declares the size's values, Diffusers' defaults standing for the
/// keys it omits, and none of the features the encoder and decoder do not serve.
impl<const N: &'static str> TryFrom<Config> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(config: Config) -> io::Result<Self> {
        let invalid = |reason: String| io::Error::new(io::ErrorKind::InvalidData, reason);
        let unsupported = |reason: &str| io::Error::new(io::ErrorKind::Unsupported, reason);
        let fixed = [
            (
                "sample_size",
                config.sample_size,
                <Self as Geometry>::Height::SIZE,
            ),
            ("in_channels", config.in_channels, PIXELS),
            ("out_channels", config.out_channels, PIXELS),
            ("latent_channels", config.latent_channels, LATENTS),
            ("layers_per_block", config.layers_per_block, LAYERS),
            ("norm_num_groups", config.norm_num_groups, GROUPS),
        ];
        if let Some((key, declared, held)) = fixed
            .into_iter()
            .find(|(_, declared, held)| declared != held)
        {
            return Err(invalid(format!(
                "{key}: {declared}, the size {N} holds {held}"
            )));
        }
        if config.block_out_channels != LEVELS {
            return Err(invalid(format!(
                "block_out_channels: {:?}, the size {N} holds {LEVELS:?}",
                config.block_out_channels
            )));
        }
        let projections = [
            ("use_quant_conv", config.use_quant_conv, "moment"),
            ("use_post_quant_conv", config.use_post_quant_conv, "latent"),
        ];
        if let Some((key, _, projection)) = projections
            .into_iter()
            .find(|(_, declared, _)| *declared == Some(false))
        {
            return Err(invalid(format!(
                "{key}: false, the size {N} holds the {projection} projection"
            )));
        }
        let plain = |types: &[String], block: &str| {
            types.len() == LEVELS.len() && types.iter().all(|declared| declared == block)
        };
        let served = [
            (
                matches!(config.act_fn.as_str(), "silu" | "swish"),
                "act_fn: the encoder and decoder activate by SiLU",
            ),
            (
                plain(&config.down_block_types, "DownEncoderBlock2D"),
                "down_block_types: every encoder level is a DownEncoderBlock2D",
            ),
            (
                plain(&config.up_block_types, "UpDecoderBlock2D"),
                "up_block_types: every decoder level is an UpDecoderBlock2D",
            ),
            (
                config.mid_block_add_attention != Some(false),
                "mid_block_add_attention: both middle blocks attend",
            ),
        ];
        match served.into_iter().find(|(served, _)| !served) {
            Some((_, reason)) => Err(unsupported(reason)),
            None => Ok(Size),
        }
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config;
}

/// Encoder body followed by a 1×1 moment projection.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Body, Projection))]
pub struct ProjectedEncoder<Body, Projection> {
    #[load(rename = "")]
    pub body: Body,
    #[load(rename = "")]
    pub projection: Projection,
}

impl<I, Body, Projection> !crate::Op<I> for ProjectedEncoder<Body, Projection> {}

impl<'s, I, Y, O, BodyState, ProjectionState, Body, Projection, Env: Copy>
    Module<I, Env, &'s mut (BodyState, ProjectionState)> for ProjectedEncoder<Body, Projection>
where
    Body: Module<I, Env, &'s mut BodyState, Output = Y>,
    Projection: for<'y> Module<&'y Y, Env, &'s mut ProjectionState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (body, projection): &'s mut (BodyState, ProjectionState),
        input: I,
    ) -> O {
        let hidden = self.body.forward(&mut *device, env, body, input);
        self.projection.forward(device, env, projection, &hidden)
    }
}

/// 1×1 latent projection followed by a decoder body.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Projection, Body))]
pub struct ProjectedDecoder<Projection, Body> {
    #[load(rename = "")]
    pub projection: Projection,
    #[load(rename = "")]
    pub body: Body,
}

impl<I, Projection, Body> !crate::Op<I> for ProjectedDecoder<Projection, Body> {}

impl<'s, I, Y, O, ProjectionState, BodyState, Projection, Body, Env: Copy>
    Module<I, Env, &'s mut (ProjectionState, BodyState)> for ProjectedDecoder<Projection, Body>
where
    Projection: Module<I, Env, &'s mut ProjectionState, Output = Y>,
    Body: for<'y> Module<&'y Y, Env, &'s mut BodyState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (projection, body): &'s mut (ProjectionState, BodyState),
        input: I,
    ) -> O {
        let hidden = self
            .projection
            .forward(&mut *device, env, projection, input);
        self.body.forward(device, env, body, &hidden)
    }
}

/// Encoder body without a 1×1 moment projection.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Body))]
pub struct UnprojectedEncoder<Body>(#[load(rename = "")] pub Body);

impl<I, Body> !crate::Op<I> for UnprojectedEncoder<Body> {}

impl<'s, I, O, BodyState, Body, Env: Copy> Module<I, Env, &'s mut (BodyState, ())>
    for UnprojectedEncoder<Body>
where
    Body: Module<I, Env, &'s mut BodyState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (body, ()): &'s mut (BodyState, ()),
        input: I,
    ) -> O {
        self.0.forward(device, env, body, input)
    }
}

/// Decoder body without a 1×1 latent projection.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Body))]
pub struct UnprojectedDecoder<Body>(#[load(rename = "")] pub Body);

impl<I, Body> !crate::Op<I> for UnprojectedDecoder<Body> {}

impl<'s, I, O, BodyState, Body, Env: Copy> Module<I, Env, &'s mut ((), BodyState)>
    for UnprojectedDecoder<Body>
where
    Body: Module<I, Env, &'s mut BodyState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((), body): &'s mut ((), BodyState),
        input: I,
    ) -> O {
        self.0.forward(device, env, body, input)
    }
}

/// Leading normalization and activation feeding a convolutional residual branch.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Norm, Activation, Branch))]
pub struct ResidualBranch<Norm, Activation, Branch> {
    #[load(rename = "")]
    pub norm: Norm,
    #[load(rename = "")]
    pub activation: Activation,
    #[load(rename = "")]
    pub branch: Branch,
}

impl<I, Norm, Activation, Branch> !crate::Op<I> for ResidualBranch<Norm, Activation, Branch> {}

impl<'s, I, Y, Z, O, NormState, ActivationState, BranchState, Norm, Activation, Branch, Env: Copy>
    Module<I, Env, &'s mut ((NormState, ActivationState), BranchState)>
    for ResidualBranch<Norm, Activation, Branch>
where
    Norm: Module<I, Env, &'s mut NormState, Output = Y>,
    Activation: for<'y> Module<&'y Y, Env, &'s mut ActivationState, Output = Z>,
    Branch: for<'z> Module<&'z Z, Env, &'s mut BranchState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((norm, activation), branch): &'s mut ((NormState, ActivationState), BranchState),
        input: I,
    ) -> O {
        let hidden = self.norm.forward(&mut *device, env, norm, input);
        let hidden = self
            .activation
            .forward(&mut *device, env, activation, &hidden);
        self.branch.forward(device, env, branch, &hidden)
    }
}

/// Spatial upsampling followed by a refinement convolution.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Upsample, Convolution))]
pub struct UpsampleConv<Upsample, Convolution> {
    #[load(rename = "")]
    pub upsample: Upsample,
    #[load(rename = "")]
    pub convolution: Convolution,
}

impl<I, Upsample, Convolution> !crate::Op<I> for UpsampleConv<Upsample, Convolution> {}

impl<'s, I, Y, O, UpsampleState, ConvolutionState, Upsample, Convolution, Env: Copy>
    Module<I, Env, &'s mut (UpsampleState, ConvolutionState)>
    for UpsampleConv<Upsample, Convolution>
where
    Upsample: Module<I, Env, &'s mut UpsampleState, Output = Y>,
    Convolution: for<'y> Module<&'y Y, Env, &'s mut ConvolutionState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (upsample, convolution): &'s mut (UpsampleState, ConvolutionState),
        input: I,
    ) -> O {
        let hidden = self.upsample.forward(&mut *device, env, upsample, input);
        self.convolution.forward(device, env, convolution, &hidden)
    }
}

/// Lends flattened spatial rows by reference to full self-attention.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Attention))]
pub struct SpatialAttention<Attention>(#[load(rename = "")] pub Attention);

impl<X, Attention> !crate::Op<X> for SpatialAttention<Attention> {}

impl<'s, X, O, AttentionState, Attention, Env: Copy> Module<X, Env, &'s mut ((), AttentionState)>
    for SpatialAttention<Attention>
where
    Attention: for<'x> Module<&'x X, Env, &'s mut AttentionState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((), attention): &'s mut ((), AttentionState),
        input: X,
    ) -> O {
        self.0.forward(device, env, attention, &input)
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
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Residual, Attention))]
pub struct VaeMiddle<Residual, Attention> {
    #[load(rename = "")]
    pub first: Residual,
    #[load(rename = "")]
    pub attention: Attention,
    #[load(rename = "")]
    pub second: Residual,
}

impl<I, Residual, Attention> !crate::Op<I> for VaeMiddle<Residual, Attention> {}

impl<'s, I, Y, Z, O, FirstState, AttentionState, SecondState, Residual, Attention, Env: Copy>
    Module<I, Env, &'s mut (FirstState, (AttentionState, SecondState))>
    for VaeMiddle<Residual, Attention>
where
    Residual: Module<I, Env, &'s mut FirstState, Output = Y>
        + Module<Z, Env, &'s mut SecondState, Output = O>,
    Attention: Module<Y, Env, &'s mut AttentionState, Output = Z>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (first, (attention, second)): &'s mut (FirstState, (AttentionState, SecondState)),
        input: I,
    ) -> O {
        let hidden = self.first.forward(&mut *device, env, first, input);
        let hidden = self.attention.forward(&mut *device, env, attention, hidden);
        self.second.forward(device, env, second, hidden)
    }
}

/// Normalization and activation followed by the output convolution.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Norm, Activation, Convolution))]
pub struct VaeHead<Norm, Activation, Convolution> {
    #[load(rename = "")]
    pub norm: Norm,
    #[load(rename = "")]
    pub activation: Activation,
    #[load(rename = "")]
    pub convolution: Convolution,
}

impl<I, Norm, Activation, Convolution> !crate::Op<I> for VaeHead<Norm, Activation, Convolution> {}

impl<
    's,
    I,
    Y,
    Z,
    O,
    NormState,
    ActivationState,
    ConvolutionState,
    Norm,
    Activation,
    Convolution,
    Env: Copy,
> Module<I, Env, &'s mut (NormState, (ActivationState, ConvolutionState))>
    for VaeHead<Norm, Activation, Convolution>
where
    Norm: Module<I, Env, &'s mut NormState, Output = Y>,
    Activation: for<'y> Module<&'y Y, Env, &'s mut ActivationState, Output = Z>,
    Convolution: for<'z> Module<&'z Z, Env, &'s mut ConvolutionState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (norm, (activation, convolution)): &'s mut (NormState, (ActivationState, ConvolutionState)),
        input: I,
    ) -> O {
        let hidden = self.norm.forward(&mut *device, env, norm, input);
        let hidden = self
            .activation
            .forward(&mut *device, env, activation, &hidden);
        self.convolution.forward(device, env, convolution, &hidden)
    }
}

/// The first residual may change channels; each resampler owns its spatial or temporal history.
pub(crate) type VaeStage<First, Residual, Resample, const REPEATS: usize> =
    convolution::Stage<convolution::Stack<First, Residual, REPEATS>, Resample>;

/// Four resolution levels retain distinct channel, extent and history types; each stage takes the
/// output of the stage before it, and the head reads the middle's.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Stem, Down0, Down1, Down2, Last, Residual, Attention, Head))]
pub struct VaeEncoder<Stem, Down0, Down1, Down2, Last, Residual, Attention, Head> {
    #[load(rename = "")]
    pub stem: Stem,
    #[load(rename = "")]
    pub down0: Down0,
    #[load(rename = "")]
    pub down1: Down1,
    #[load(rename = "")]
    pub down2: Down2,
    #[load(rename = "")]
    pub last: Last,
    #[load(rename = "")]
    pub middle: VaeMiddle<Residual, Attention>,
    #[load(rename = "")]
    pub head: Head,
}

impl<I, Stem, Down0, Down1, Down2, Last, Residual, Attention, Head> !crate::Op<I>
    for VaeEncoder<Stem, Down0, Down1, Down2, Last, Residual, Attention, Head>
{
}

impl<
    's,
    I,
    Y0,
    Y1,
    Y2,
    Y3,
    Y4,
    Y5,
    O,
    StemState,
    Down0State,
    Down1State,
    Down2State,
    LastState,
    MiddleState,
    HeadState,
    Stem,
    Down0,
    Down1,
    Down2,
    Last,
    Residual,
    Attention,
    Head,
    Env: Copy,
>
    Module<
        I,
        Env,
        &'s mut (
            StemState,
            (
                (Down0State, (Down1State, (Down2State, LastState))),
                (MiddleState, HeadState),
            ),
        ),
    > for VaeEncoder<Stem, Down0, Down1, Down2, Last, Residual, Attention, Head>
where
    Stem: Module<I, Env, &'s mut StemState, Output = Y0>,
    Down0: Module<Y0, Env, &'s mut Down0State, Output = Y1>,
    Down1: Module<Y1, Env, &'s mut Down1State, Output = Y2>,
    Down2: Module<Y2, Env, &'s mut Down2State, Output = Y3>,
    Last: Module<Y3, Env, &'s mut LastState, Output = Y4>,
    VaeMiddle<Residual, Attention>: Module<Y4, Env, &'s mut MiddleState, Output = Y5>,
    Head: for<'y> Module<&'y Y5, Env, &'s mut HeadState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (stem, ((down0, (down1, (down2, last))), (middle, head))): &'s mut (
            StemState,
            (
                (Down0State, (Down1State, (Down2State, LastState))),
                (MiddleState, HeadState),
            ),
        ),
        input: I,
    ) -> O {
        let hidden = self.stem.forward(&mut *device, env, stem, input);
        let hidden = self.down0.forward(&mut *device, env, down0, hidden);
        let hidden = self.down1.forward(&mut *device, env, down1, hidden);
        let hidden = self.down2.forward(&mut *device, env, down2, hidden);
        let hidden = self.last.forward(&mut *device, env, last, hidden);
        let hidden = self.middle.forward(&mut *device, env, middle, hidden);
        self.head.forward(device, env, head, &hidden)
    }
}

/// Latent stem and middle blocks followed by four decoding stages and an output head.
#[derive(Clone, DeviceSend, Load, Residency)]
#[residency(children(Stem, Residual, Attention, Up3, Up2, Up1, Last, Head))]
pub struct VaeDecoder<Stem, Residual, Attention, Up3, Up2, Up1, Last, Head> {
    #[load(rename = "")]
    pub stem: Stem,
    #[load(rename = "")]
    pub middle: VaeMiddle<Residual, Attention>,
    #[load(rename = "")]
    pub up3: Up3,
    #[load(rename = "")]
    pub up2: Up2,
    #[load(rename = "")]
    pub up1: Up1,
    #[load(rename = "")]
    pub last: Last,
    #[load(rename = "")]
    pub head: Head,
}

impl<I, Stem, Residual, Attention, Up3, Up2, Up1, Last, Head> !crate::Op<I>
    for VaeDecoder<Stem, Residual, Attention, Up3, Up2, Up1, Last, Head>
{
}

impl<
    's,
    I,
    Y0,
    Y1,
    Y2,
    Y3,
    Y4,
    Y5,
    O,
    StemState,
    MiddleState,
    Up3State,
    Up2State,
    Up1State,
    LastState,
    HeadState,
    Stem,
    Residual,
    Attention,
    Up3,
    Up2,
    Up1,
    Last,
    Head,
    Env: Copy,
>
    Module<
        I,
        Env,
        &'s mut (
            StemState,
            (
                MiddleState,
                ((Up3State, (Up2State, (Up1State, LastState))), HeadState),
            ),
        ),
    > for VaeDecoder<Stem, Residual, Attention, Up3, Up2, Up1, Last, Head>
where
    Stem: Module<I, Env, &'s mut StemState, Output = Y0>,
    VaeMiddle<Residual, Attention>: Module<Y0, Env, &'s mut MiddleState, Output = Y1>,
    Up3: Module<Y1, Env, &'s mut Up3State, Output = Y2>,
    Up2: Module<Y2, Env, &'s mut Up2State, Output = Y3>,
    Up1: Module<Y3, Env, &'s mut Up1State, Output = Y4>,
    Last: Module<Y4, Env, &'s mut LastState, Output = Y5>,
    Head: for<'y> Module<&'y Y5, Env, &'s mut HeadState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (stem, (middle, ((up3, (up2, (up1, last))), head))): &'s mut (
            StemState,
            (
                MiddleState,
                ((Up3State, (Up2State, (Up1State, LastState))), HeadState),
            ),
        ),
        input: I,
    ) -> O {
        let hidden = self.stem.forward(&mut *device, env, stem, input);
        let hidden = self.middle.forward(&mut *device, env, middle, hidden);
        let hidden = self.up3.forward(&mut *device, env, up3, hidden);
        let hidden = self.up2.forward(&mut *device, env, up2, hidden);
        let hidden = self.up1.forward(&mut *device, env, up1, hidden);
        let hidden = self.last.forward(&mut *device, env, last, hidden);
        self.head.forward(device, env, head, &hidden)
    }
}

/// Source: Diffusers `src/diffusers/models/autoencoders/autoencoder_kl.py`.
/// Encoder features parameterize a posterior whose latent is passed to the decoder.
pub type AutoencoderKL<Encoder, Posterior, Decoder> =
    language::Readout<language::Pooler<Encoder, Posterior>, Decoder>;
