//! FLUX.1: paired text and image streams, then one joint stream.
//!
//! - Checkpoints share the transformer and differ in `GUIDED`: a guidance-distilled one, which
//!   declares `guidance_embeds`, embeds the guidance scale; a timestep-distilled one has none.
pub use super::dit::Width;
use crate::Module;
use crate::functional::convolution::image;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::functional::rotary;
use crate::functional::shape::Sum;
use crate::modules::activation::{NewGelu, Silu};
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::diffusion::AdaptiveNorm;
use crate::modules::elementwise::Add;
use crate::modules::linear;
use crate::modules::normalization::head::HeadNorm;
use crate::modules::rotary::Adjacent;
use crate::modules::sequence::Concat;
use crate::modules::shape::Split;
use crate::modules::{attention, diffusion, feedforward};
use crate::tensor::memory::Rows;
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::backend::Runtime;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub mod joint;
pub mod pipeline;
pub mod stream;

/// Latent velocity predictor, with a learned-guidance embedding when `GUIDED`.
pub type FluxTransformer2DModel<I, T, const GUIDED: bool> = diffusion::Transformer<
    Embedding,
    Conditioning<GUIDED>,
    Body<I, T>,
    diffusion::Head<
        Modulation<Width<6144>, Split<Width<3072>, Width<3072>>>,
        AdaptiveNorm,
        Linear<Width<3072>, Latent>,
    >,
>;

/// Projects latent patches and text tokens into their shared hidden width.
#[derive(DeviceSend)]
pub struct Embedding {
    /// Latent-patch feature projection.
    pub image: Linear<Latent, Width<3072>>,
    /// Token-level text projection.
    pub text: Linear<Joint, Width<3072>>,
}

impl<I: AxisName, T: AxisName> Module<(&Sample<I>, &Encoded<T>)> for Embedding {
    type Output = (Hidden<T>, Hidden<I>);

    fn forward(
        &self,
        device: &mut Device,
        (image, text): (&Sample<I>, &Encoded<T>),
    ) -> Self::Output {
        let text = self.text.forward(&mut *device, &text.tokens);
        let image = self.image.forward(device, image);
        (text, image)
    }
}

type Linear<I, O> = linear::Linear<
    HbmTensor<bf16, m![1], m![{ Symbol<Outputs<O>> }, { Symbol<Inputs<I>> }]>,
    [HbmTensor<bf16, m![1], m![{ Symbol<Outputs<O>> }]>; 1],
>;

/// Adds time, optional learned guidance, and pooled text embeddings.
#[derive(DeviceSend)]
pub struct Conditioning<const GUIDED: bool> {
    /// Sinusoidal time embedding and learned projection.
    pub time: TimeEmbedding,
    /// The learned-guidance embedding, with the time embedding's scalar input convention.
    pub guidance: Guidance<TimeEmbedding, GUIDED>,
    /// Pooled text projection into the conditioning width.
    pub text: Mlp<Pooled, Width<3072>, Silu>,
}

/// Sinusoidal time or guidance embedding followed by its feed-forward projection.
#[derive(DeviceSend)]
pub struct TimeEmbedding {
    pub time: diffusion::Time<Width<256>>,
    pub mlp: Mlp<Width<256>, Width<3072>, Silu>,
}

impl<I, E, O> Module<I> for TimeEmbedding
where
    diffusion::Time<Width<256>>: Module<I, Output = E>,
    Mlp<Width<256>, Width<3072>, Silu>: for<'e> Module<&'e E, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let embedded = self.time.forward(&mut *device, input);
        self.mlp.forward(device, &embedded)
    }
}

type Mlp<I, O, A> = feedforward::Mlp<Linear<I, Width<3072>>, A, Linear<Width<3072>, O>>;

/// What learned guidance adds to a model or its input: a `T` when `GUIDED`, nothing otherwise.
pub struct Guidance<T, const GUIDED: bool>(Option<T>);

impl<T> Guidance<T, true> {
    pub const fn new(value: T) -> Self {
        Self(Some(value))
    }
}

impl<T> Default for Guidance<T, false> {
    fn default() -> Self {
        Self(None)
    }
}

impl<T: DeviceSend, const GUIDED: bool> DeviceSend for Guidance<T, GUIDED> {
    fn prepare(&self, device: &<CurrentBackend as Runtime>::Device) -> Result<(), Error> {
        self.0.iter().try_for_each(|value| value.prepare(device))
    }

    fn arguments<'a>(&'a self, access: Access, bind: &mut Bind<'a, '_>) -> Result<(), Error> {
        self.0
            .iter()
            .try_for_each(|value| value.arguments(access, bind))
    }
}

/// Dual-stream layers followed by joint-stream layers, retaining image rows only.
pub type Body<I, T> = DualStream<[Dual<I, T>; LAYERS], Join, [Single; SINGLE_LAYERS], Suffix<T, I>>;

type Dual<I, T> = stream::Dual<
    stream::Stream<
        Modulation<Width<18432>, Split<Width<9216>, Width<9216>>>,
        AdaptiveNorm,
        FeedForward,
        Add,
    >,
    stream::Stream<
        Modulation<Width<18432>, Split<Width<9216>, Width<9216>>>,
        AdaptiveNorm,
        FeedForward,
        Add,
    >,
    joint::Joint<
        Projection,
        Projection,
        JoinQkv,
        Adjacent<Head>,
        Attend,
        SplitRows<T, I>,
        Linear<Width<3072>, Width<3072>>,
        Linear<Width<3072>, Width<3072>>,
    >,
>;

/// Activates the conditioning vector, projects it and splits its modulation parameters.
#[derive(DeviceSend)]
pub struct Modulation<O: AxisName, Split> {
    pub activation: Silu,
    pub projection: Linear<Width<3072>, O>,
    pub split: Split,
}

impl<I, A, P, Out, O: AxisName, Split> Module<I> for Modulation<O, Split>
where
    Silu: Module<I, Output = A>,
    Linear<Width<3072>, O>: for<'a> Module<&'a A, Output = P>,
    Split: for<'p> Module<&'p P, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let activated = self.activation.forward(&mut *device, input);
        let projected = self.projection.forward(&mut *device, &activated);
        self.split.forward(device, &projected)
    }
}

pub type FeedForward =
    feedforward::Mlp<Linear<Width<3072>, Width<12288>>, NewGelu, Linear<Width<12288>, Width<3072>>>;

pub type Projection = attention::NormalizedQkv<
    attention::Projection<Linear<Width<3072>, Width<3072>>>,
    HeadNorm<Head>,
    HeadNorm<Head>,
>;

/// Concatenates matching query, key, and value streams along their row axes.
#[derive(Default, DeviceSend)]
pub struct JoinQkv;

impl<A: AxisName, B: AxisName> Module<(&Qkv<A>, &Qkv<B>)> for JoinQkv {
    type Output = Qkv<Sum<A, B>>;

    fn forward(&self, device: &mut Device, (first, second): (&Qkv<A>, &Qkv<B>)) -> Self::Output {
        let query = Concat.forward(&mut *device, (&first.0, &second.0));
        let key = Concat.forward(&mut *device, (&first.1, &second.1));
        let value = Concat.forward(device, (&first.2, &second.2));
        (query, key, value)
    }
}

type Attend = DotProduct<PhantomData<Heads>, Scalar<f32>>;

/// Projects QKV from hidden rows and applies joint rotary positions to the projected triple.
#[derive(Clone, DeviceSend)]
pub struct PositionedQkv<Qkv, Position> {
    pub qkv: Qkv,
    pub position: Position,
}

impl<X, P, Y, O, Qkv, Position> Module<(X, P)> for PositionedQkv<Qkv, Position>
where
    Qkv: Module<X, Output = Y>,
    Position: Module<(Y, P), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, positions): (X, P)) -> O {
        let projected = self.qkv.forward(&mut *device, input);
        self.position.forward(device, (projected, positions))
    }
}

/// Up-projects hidden rows and applies the single-stream feed-forward activation.
#[derive(Clone, DeviceSend)]
pub struct ActivatedUp<Projection, Activation> {
    pub projection: Projection,
    pub activation: Activation,
}

impl<I, Y, O, Projection, Activation> Module<I> for ActivatedUp<Projection, Activation>
where
    Projection: Module<I, Output = Y>,
    Activation: for<'y> Module<&'y Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        self.activation.forward(device, &projected)
    }
}

type Single = stream::Single<
    Modulation<Width<9216>, Split<Width<6144>, Width<3072>>>,
    AdaptiveNorm,
    PositionedQkv<Projection, Adjacent<Head>>,
    Attend,
    ActivatedUp<Linear<Width<3072>, Width<12288>>, NewGelu>,
    Columns<Width<15360>>,
    Linear<Width<15360>, Width<3072>>,
    Add,
>;

/// Joins text and image hidden rows, in that order, for joint-stream layers.
#[derive(Default, DeviceSend)]
pub struct Join;

impl<A: AxisName, B: AxisName> Module<&(Hidden<A>, Hidden<B>)> for Join {
    type Output = (Hidden<Sum<A, B>>, ());

    fn forward(
        &self,
        device: &mut Device,
        (first, second): &(Hidden<A>, Hidden<B>),
    ) -> Self::Output {
        (Concat.forward(device, (first, second)), ())
    }
}

/// Packed 2×2 latent patches with 64 features per row.
pub type Sample<R> = Rows<f32, R, Latent>;

/// Rotary phases for text rows followed by image rows.
pub type Phases<I, T> = rotary::Phases<Sum<T, I>, Head>;

type Hidden<R> = Rows<f32, R, Width<3072>>;

/// One conditioning vector in the transformer's hidden width.
pub type Vector = image::Vector<Width<3072>>;
type Qkv<R> = (Hidden<R>, Hidden<R>, Hidden<R>);

/// Token-level and pooled text conditioning from separate encoders.
#[derive(DeviceSend)]
pub struct Encoded<T: AxisName> {
    /// T5 token features, including padded rows required by the compiled shape.
    pub tokens: Rows<f32, T, Joint>,
    /// CLIP pooled text vector.
    pub pooled: image::Vector<Pooled>,
}

/// Latent patches, text features, conditioning scalars, and joint rotary phases.
#[derive(DeviceSend)]
pub struct Context<I: AxisName, T: AxisName, const GUIDED: bool> {
    /// Current packed latent patches.
    pub sample: Sample<I>,
    /// Token-level and pooled text features.
    pub encoded: Encoded<T>,
    /// Training timestep rather than an unscaled scheduler sigma.
    pub time: Scalar<f32>,
    /// The learned-guidance input, independent of classifier-free guidance.
    pub guidance: Guidance<Scalar<f32>, GUIDED>,
    /// Position phases in text-then-image row order.
    pub phases: Phases<I, T>,
}

/// Features of a packed latent patch: `in_channels`, and the prediction's `out_channels`.
type Latent = Width<64>;

/// Features of a T5 token: `joint_attention_dim`.
type Joint = Width<4096>;

/// Features of the pooled CLIP vector: `pooled_projection_dim`.
type Pooled = Width<768>;

/// Attention heads: `num_attention_heads`.
type Heads = Width<24>;

/// Features of a head: `attention_head_dim`.
type Head = Width<128>;

/// Paired text and image layers: `num_layers`.
const LAYERS: usize = 19;

/// Joint layers: `num_single_layers`.
const SINGLE_LAYERS: usize = 38;

/// Features of a head the stream, row and column coordinates rotate: `axes_dims_rope`.
const AXES: [usize; 3] = [16, 56, 56];

/// Encodes each conditioning branch independently using the shared encoder.
#[derive(Clone, DeviceSend)]
pub struct ConditionBatch<Encoder>(pub Encoder);

impl<I, O, Encoder, const N: usize> Module<[I; N]> for ConditionBatch<Encoder>
where
    Encoder: Module<I, Output = O>,
{
    type Output = [O; N];

    fn forward(&self, device: &mut Device, inputs: [I; N]) -> [O; N] {
        inputs.map(|input| self.0.forward(&mut *device, input))
    }
}

impl<'s, I, O, Encoder, EncoderState, const N: usize, Env: Copy>
    Module<([I; N], Env, &'s mut [EncoderState; N])> for ConditionBatch<Encoder>
where
    Encoder: Module<(I, Env, &'s mut EncoderState), Output = O>,
{
    type Output = [O; N];

    fn forward(
        &self,
        device: &mut Device,
        (inputs, env, state): ([I; N], Env, &'s mut [EncoderState; N]),
    ) -> [O; N] {
        let mut slots = state.iter_mut();
        inputs.map(|input| {
            let slot = slots.next().expect("one slot for each input");
            self.0.forward(&mut *device, (input, env, slot))
        })
    }
}

/// Runs two streams, joins them for a shared body and selects output using the retained spans.
#[derive(DeviceSend)]
pub struct DualStream<First, Join, Second, Select> {
    pub first: First,
    pub join: Join,
    pub second: Second,
    pub select: Select,
}

impl<'e, X, Y, Z, W, O, S, E, FirstEnv, SecondEnv, First, Join, Second, Select>
    Module<((X, Y), (&'e E, (FirstEnv, SecondEnv)))> for DualStream<First, Join, Second, Select>
where
    First: Module<((X, Y), (&'e E, FirstEnv)), Output = (X, Y)>,
    Join: for<'x> Module<&'x (X, Y), Output = (Z, S)>,
    Second: Module<(Z, (&'e E, SecondEnv)), Output = W>,
    Select: for<'x> Module<(&'x W, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (first_env, second_env))): ((X, Y), (&'e E, (FirstEnv, SecondEnv))),
    ) -> Self::Output {
        let hidden = self
            .first
            .forward(&mut *device, (hidden, (condition, first_env)));
        let (hidden, spans) = self.join.forward(&mut *device, &hidden);
        let hidden = self
            .second
            .forward(&mut *device, (hidden, (condition, second_env)));
        self.select.forward(device, (&hidden, spans))
    }
}

/// The env holds the condition, then the first stage's reader and the second's; the state holds
/// both stages' slots.
impl<
    's,
    'e,
    X,
    Y,
    Z,
    W,
    O,
    S,
    E,
    FirstEnv,
    SecondEnv,
    FirstState,
    SecondState,
    First,
    Join,
    Second,
    Select,
>
    Module<(
        (X, Y),
        (&'e E, (FirstEnv, SecondEnv)),
        &'s mut (FirstState, SecondState),
    )> for DualStream<First, Join, Second, Select>
where
    First: Module<((X, Y), (&'e E, FirstEnv), &'s mut FirstState), Output = (X, Y)>,
    Join: for<'x> Module<&'x (X, Y), Output = (Z, S)>,
    Second: Module<(Z, (&'e E, SecondEnv), &'s mut SecondState), Output = W>,
    Select: for<'x> Module<(&'x W, S), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, (first_env, second_env)), (first, second)): (
            (X, Y),
            (&'e E, (FirstEnv, SecondEnv)),
            &'s mut (FirstState, SecondState),
        ),
    ) -> Self::Output {
        let hidden = self
            .first
            .forward(&mut *device, (hidden, (condition, first_env), first));
        let (hidden, spans) = self.join.forward(&mut *device, &hidden);
        let hidden = self
            .second
            .forward(&mut *device, (hidden, (condition, second_env), second));
        self.select.forward(device, (&hidden, spans))
    }
}

/// A joined sequence as its two parts.
#[derive(DeviceSend)]
pub struct SplitRows<A, B>(pub PhantomData<(A, B)>);

impl<A, B> Clone for SplitRows<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for SplitRows<A, B> {}

impl<A, B> Default for SplitRows<A, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<W: AxisName, A: AxisName, B: AxisName> Module<&Rows<f32, Sum<A, B>, W>> for SplitRows<A, B> {
    type Output = (Rows<f32, A, W>, Rows<f32, B, W>);

    fn forward(&self, _: &mut Device, _: &Rows<f32, Sum<A, B>, W>) -> Self::Output {
        todo!("NPU split of contiguous token rows at the first sequence length")
    }
}

/// The rows of a joined sequence after its first part.
#[derive(DeviceSend)]
pub struct Suffix<A, B>(pub PhantomData<(A, B)>);

impl<A, B> Clone for Suffix<A, B> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<A, B> Copy for Suffix<A, B> {}

impl<A, B> Default for Suffix<A, B> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<W: AxisName, A: AxisName, B: AxisName> Module<(&Rows<f32, Sum<A, B>, W>, ())>
    for Suffix<A, B>
{
    type Output = Rows<f32, B, W>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, Sum<A, B>, W>, ())) -> Self::Output {
        todo!("NPU selection of the rows following a statically sized prefix")
    }
}

/// Feature columns of two inputs in one row, the first's before the second's.
#[derive(DeviceSend)]
pub struct Columns<Output>(pub PhantomData<Output>);

impl<Output> Clone for Columns<Output> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Output> Copy for Columns<Output> {}

impl<Output> Default for Columns<Output> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<A: AxisName, B: AxisName, R: AxisName, Output: AxisName>
    Module<(&Rows<f32, R, A>, &Rows<f32, R, B>)> for Columns<Output>
{
    type Output = Rows<f32, R, Output>;

    fn forward(&self, _: &mut Device, _: (&Rows<f32, R, A>, &Rows<f32, R, B>)) -> Self::Output {
        const { assert!(Output::SIZE == A::SIZE + B::SIZE) };
        todo!("NPU feature concatenation, first input columns before second")
    }
}
