//! FLUX.1: paired text and image streams, then one joint stream.
//!
//! - Checkpoints share the transformer and differ in `GUIDED`: a guidance-distilled one, which
//!   declares `guidance_embeds`, embeds the guidance scale; a timestep-distilled one has none.
//! - Generation is text-conditioned flow matching with caller-owned noise and sigma schedules.

pub use super::dit_transformer_2d_model::Width;
use crate::Module;
use crate::functional::attention::table::Offset;
use crate::functional::convolution::image::{ChannelFirst, ChannelLast, Grid, Image};
use crate::functional::convolution::{Double, image};
use crate::functional::elementwise::lerp::Weight;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::functional::rotary;
use crate::functional::shape::{Sum, reshape};
use crate::models::diffusion::autoencoder_kl;
use crate::models::encoder::clip::text_model;
use crate::models::encoder_decoder::t5;
use crate::modules::activation::{NewGelu, Silu};
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::diffusion::{AdaptiveNorm, Values, guidance};
use crate::modules::elementwise::{Add, Denormalize, Scale};
use crate::modules::identity::First;
use crate::modules::image::Unpatch;
use crate::modules::normalization::head::HeadNorm;
use crate::modules::rotary::Adjacent;
use crate::modules::sequence::Concat;
use crate::modules::shape::Split;
use crate::modules::{attention, diffusion, feedforward, linear};
use crate::tensor::memory::{Optional, Rows};
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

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
    pub text: Linear<JointWidth, Width<3072>>,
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
#[derive(DeviceSend)]
pub struct Guidance<T, const GUIDED: bool>(Optional<T>);

impl<T> Guidance<T, true> {
    pub const fn new(value: T) -> Self {
        Self(Optional(Some(value)))
    }
}

impl<T> Default for Guidance<T, false> {
    fn default() -> Self {
        Self(Optional(None))
    }
}

/// Dual-stream layers followed by joint-stream layers, retaining image rows only.
pub type Body<I, T> =
    DualStream<[DualLayer<I, T>; LAYERS], Join, [SingleLayer; SINGLE_LAYERS], Suffix<T, I>>;

type DualLayer<I, T> = Dual<
    Stream<
        Modulation<Width<18432>, Split<Width<9216>, Width<9216>>>,
        AdaptiveNorm,
        FeedForward,
        Add,
    >,
    Stream<
        Modulation<Width<18432>, Split<Width<9216>, Width<9216>>>,
        AdaptiveNorm,
        FeedForward,
        Add,
    >,
    Joint<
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

type SingleLayer = Single<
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
pub type Sample<R = Patches> = Rows<f32, R, Latent>;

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
    pub tokens: Rows<f32, T, JointWidth>,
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
type JointWidth = Width<4096>;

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

// # Dual and single layers

/// One stream's modulation, norms, feed-forward and gate in a dual-stream layer.
#[derive(DeviceSend)]
pub struct Stream<Modulation, Norm, FeedForward, Gate> {
    pub modulation: Modulation,
    pub norms: [Norm; 2],
    pub feedforward: FeedForward,
    pub gate: Gate,
}

/// Updates two streams through one joint attention, then a modulated feed-forward per stream.
#[derive(DeviceSend)]
pub struct Dual<Left, Right, Attention, Extra = First> {
    pub streams: (Left, Right),
    pub attention: Attention,
    pub extra: Extra,
}

impl<
    'e,
    X,
    Y,
    E,
    S: Copy,
    LM,
    LG,
    RM,
    RG,
    LeftModulation,
    LeftNorm,
    LeftFeedForward,
    LeftGate,
    RightModulation,
    RightNorm,
    RightFeedForward,
    RightGate,
    Attention,
    Extra,
    Env: Copy,
> Module<((X, Y), (&'e E, (Env, S)))>
    for Dual<
        Stream<LeftModulation, LeftNorm, LeftFeedForward, LeftGate>,
        Stream<RightModulation, RightNorm, RightFeedForward, RightGate>,
        Attention,
        Extra,
    >
where
    LeftModulation: Module<&'e E, Output = ((LM, LG), (LM, LG))>,
    LeftNorm: for<'x, 'm> Module<(&'x X, &'m LM), Output = X>,
    LeftFeedForward: for<'x> Module<&'x X, Output = X>,
    LeftGate: for<'a, 'b, 'g> Module<(&'a X, &'b X, &'g LG), Output = X>,
    RightModulation: Module<&'e E, Output = ((RM, RG), (RM, RG))>,
    RightNorm: for<'y, 'm> Module<(&'y Y, &'m RM), Output = Y>,
    RightFeedForward: for<'y> Module<&'y Y, Output = Y>,
    RightGate: for<'a, 'b, 'g> Module<(&'a Y, &'b Y, &'g RG), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env), Output = (X, Y)>,
    Extra: for<'a, 'b> Module<(X, (&'a X, &'b E, S)), Output = X>,
{
    type Output = (X, Y);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), (condition, (env, extra))): ((X, Y), (&'e E, (Env, S))),
    ) -> Self::Output {
        let (image, text) = &self.streams;
        let ((ln1, lg1), (ln2, lg2)) = image.modulation.forward(&mut *device, condition);
        let ((rn1, rg1), (rn2, rg2)) = text.modulation.forward(&mut *device, condition);
        let normalized = (
            image.norms[0].forward(&mut *device, (&left, &ln1)),
            text.norms[0].forward(&mut *device, (&right, &rn1)),
        );
        let (attention, context) = self.attention.forward(&mut *device, (&normalized, env));
        let updated = image.gate.forward(&mut *device, (&left, &attention, &lg1));
        let left = self
            .extra
            .forward(&mut *device, (updated, (&left, condition, extra)));
        let right = text.gate.forward(&mut *device, (&right, &context, &rg1));
        let normalized = image.norms[1].forward(&mut *device, (&left, &ln2));
        let fed = image.feedforward.forward(&mut *device, &normalized);
        let left = image.gate.forward(&mut *device, (&left, &fed, &lg2));
        let normalized = text.norms[1].forward(&mut *device, (&right, &rn2));
        let fed = text.feedforward.forward(&mut *device, &normalized);
        let right = text.gate.forward(device, (&right, &fed, &rg2));
        (left, right)
    }
}

/// The env holds the condition, the joint attention's context and the extra stage's operand; the
/// state holds the attention and extra slots.
impl<
    's,
    'e,
    X,
    Y,
    E,
    S: Copy,
    LM,
    LG,
    RM,
    RG,
    AttentionState,
    ExtraState,
    LeftModulation,
    LeftNorm,
    LeftFeedForward,
    LeftGate,
    RightModulation,
    RightNorm,
    RightFeedForward,
    RightGate,
    Attention,
    Extra,
    Env: Copy,
>
    Module<(
        (X, Y),
        (&'e E, (Env, S)),
        &'s mut (AttentionState, ExtraState),
    )>
    for Dual<
        Stream<LeftModulation, LeftNorm, LeftFeedForward, LeftGate>,
        Stream<RightModulation, RightNorm, RightFeedForward, RightGate>,
        Attention,
        Extra,
    >
where
    LeftModulation: Module<&'e E, Output = ((LM, LG), (LM, LG))>,
    LeftNorm: for<'x, 'm> Module<(&'x X, &'m LM), Output = X>,
    LeftFeedForward: for<'x> Module<&'x X, Output = X>,
    LeftGate: for<'a, 'b, 'g> Module<(&'a X, &'b X, &'g LG), Output = X>,
    RightModulation: Module<&'e E, Output = ((RM, RG), (RM, RG))>,
    RightNorm: for<'y, 'm> Module<(&'y Y, &'m RM), Output = Y>,
    RightFeedForward: for<'y> Module<&'y Y, Output = Y>,
    RightGate: for<'a, 'b, 'g> Module<(&'a Y, &'b Y, &'g RG), Output = Y>,
    Attention: for<'a> Module<(&'a (X, Y), Env, &'s mut AttentionState), Output = (X, Y)>,
    Extra: for<'a, 'b> Module<((X, (&'a X, &'b E, S)), Env, &'s mut ExtraState), Output = X>,
{
    type Output = (X, Y);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), (condition, (env, extra)), (attention, extra_state)): (
            (X, Y),
            (&'e E, (Env, S)),
            &'s mut (AttentionState, ExtraState),
        ),
    ) -> Self::Output {
        let (image, text) = &self.streams;
        let ((ln1, lg1), (ln2, lg2)) = image.modulation.forward(&mut *device, condition);
        let ((rn1, rg1), (rn2, rg2)) = text.modulation.forward(&mut *device, condition);
        let normalized = (
            image.norms[0].forward(&mut *device, (&left, &ln1)),
            text.norms[0].forward(&mut *device, (&right, &rn1)),
        );
        let (attention, context) = self
            .attention
            .forward(&mut *device, (&normalized, env, attention));
        let updated = image.gate.forward(&mut *device, (&left, &attention, &lg1));
        let left = self.extra.forward(
            &mut *device,
            ((updated, (&left, condition, extra)), env, extra_state),
        );
        let right = text.gate.forward(&mut *device, (&right, &context, &rg1));
        let normalized = image.norms[1].forward(&mut *device, (&left, &ln2));
        let fed = image.feedforward.forward(&mut *device, &normalized);
        let left = image.gate.forward(&mut *device, (&left, &fed, &lg2));
        let normalized = text.norms[1].forward(&mut *device, (&right, &rn2));
        let fed = text.feedforward.forward(&mut *device, &normalized);
        let right = text.gate.forward(device, (&right, &fed, &rg2));
        (left, right)
    }
}

/// A modulated gated residual whose branch joins attention and feed-forward outputs, projected.
#[derive(DeviceSend)]
pub struct Single<Modulation, Norm, Qkv, Attend, FeedForward, Join, Projection, Gate> {
    pub modulation: Modulation,
    pub norm: Norm,
    pub qkv: Qkv,
    pub attend: Attend,
    pub feedforward: FeedForward,
    pub join: Join,
    pub projection: Projection,
    pub gate: Gate,
}

impl<
    'e,
    X,
    E,
    M,
    G,
    P: Copy,
    R: Copy,
    Q,
    K,
    V,
    A,
    F,
    J,
    Modulation,
    Norm,
    Qkv,
    Attend,
    FeedForward,
    Join,
    Projection,
    Gate,
> Module<(X, (&'e E, &'e attention::Context<P, (), R>))>
    for Single<Modulation, Norm, Qkv, Attend, FeedForward, Join, Projection, Gate>
where
    Modulation: Module<&'e E, Output = (M, G)>,
    Norm: for<'a, 'b> Module<(&'a X, &'b M), Output = X>,
    Qkv: for<'x> Module<(&'x X, P), Output = (Q, K, V)>,
    Attend: for<'b> Module<(&'b Q, &'b K, &'b V, R), Output = A>,
    FeedForward: for<'x> Module<&'x X, Output = F>,
    Join: for<'a, 'b> Module<(&'a A, &'b F), Output = J>,
    Projection: for<'x> Module<&'x J, Output = X>,
    Gate: for<'a, 'b, 'c> Module<(&'a X, &'b X, &'c G), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (condition, context)): (X, (&'e E, &'e attention::Context<P, (), R>)),
    ) -> X {
        let (modulation, gate) = self.modulation.forward(&mut *device, condition);
        let normalized = self.norm.forward(&mut *device, (&hidden, &modulation));
        let (query, keys, values) =
            (self.qkv).forward(&mut *device, (&normalized, context.positions));
        let attended = (self.attend).forward(&mut *device, (&query, &keys, &values, context.read));
        let fed = self.feedforward.forward(&mut *device, &normalized);
        let joined = self.join.forward(&mut *device, (&attended, &fed));
        let projected = self.projection.forward(&mut *device, &joined);
        self.gate.forward(device, (&hidden, &projected, &gate))
    }
}

// # Joint attention

/// Joins projected QKV from two streams, attends jointly and projects each split output.
#[derive(DeviceSend)]
pub struct Joint<LeftQkv, RightQkv, Join, Position, Attend, Split, LeftOutput, RightOutput> {
    pub left: LeftQkv,
    pub right: RightQkv,
    pub join: Join,
    pub position: Position,
    pub attend: Attend,
    pub split: Split,
    pub outputs: (LeftOutput, RightOutput),
}

impl<
    'e,
    X,
    Y,
    C: Copy,
    Left,
    Right,
    J,
    P,
    A,
    B,
    L,
    R,
    O,
    LeftQkv,
    RightQkv,
    Join,
    Position,
    Attend,
    Split,
    LeftOutput,
    RightOutput,
> Module<(&(X, Y), &'e attention::Context<C, (), ()>)>
    for Joint<LeftQkv, RightQkv, Join, Position, Attend, Split, LeftOutput, RightOutput>
where
    LeftQkv: for<'x> Module<&'x X, Output = Left>,
    RightQkv: for<'x> Module<&'x Y, Output = Right>,
    Join: for<'a, 'b> Module<(&'a Left, &'b Right), Output = J>,
    Position: Module<(J, C), Output = P>,
    Attend: for<'x> Module<&'x P, Output = O>,
    Split: for<'x> Module<&'x O, Output = (A, B)>,
    LeftOutput: for<'x> Module<&'x A, Output = L>,
    RightOutput: for<'x> Module<&'x B, Output = R>,
{
    type Output = (L, R);

    fn forward(
        &self,
        device: &mut Device,
        ((left, right), env): (&(X, Y), &'e attention::Context<C, (), ()>),
    ) -> Self::Output {
        let left = self.left.forward(&mut *device, left);
        let right = self.right.forward(&mut *device, right);
        let joined = self.join.forward(&mut *device, (&left, &right));
        let positioned = self.position.forward(&mut *device, (joined, env.positions));
        let attended = self.attend.forward(&mut *device, &positioned);
        let (left, right) = self.split.forward(&mut *device, &attended);
        let left = self.outputs.0.forward(&mut *device, &left);
        let right = self.outputs.1.forward(device, &right);
        (left, right)
    }
}

// # Generation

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
        Clip: for<'i> Module<&'i mut C, Output = image::Vector<Width<768>>>,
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
    pub type Clip = text_model::Encoder<
        text_model::Text<Width<49408>, Tokens<77>, Width<768>, Width<3072>, Width<12>, 12>,
        Identity,
    >;

    /// Token-level text features from the gated feed-forward tower.
    pub type T5 = t5::encoder::Encoder<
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
        pub type Output = super::super::Phases<Patches, Text>;
    }

    /// Three coordinates per joint row: stream, spatial row, and spatial column.
    pub type Coordinates = HbmTensor<f32, m![1], m![{Symbol<Sum<Text,Patches>>},3]>;

    /// Text operands and byte offset of the selected pooling row.
    pub type ClipInput = (text_model::Operands<Width<768>, Tokens<77>, 12>, Offset);

    /// Text operands and coordinates in the same joint row order as attention.
    #[derive(DeviceSend)]
    pub struct Context<
        C = ClipInput,
        T = t5::encoder::Context<Width<4096>, Text, 24>,
        R = Coordinates,
    > {
        /// Pooled text inputs and row selection.
        pub clip: C,
        /// Token text inputs and writable layer captures.
        pub t5: T,
        /// Text rows precede image rows; coordinates are (stream, row, column).
        pub coordinates: R,
    }

    /// Token features, pooled vector, and text-then-image rotary phases.
    pub type Output = (
        (Rows<f32, Text, Width<4096>>, image::Vector<Width<768>>),
        Phases<Patches, Text>,
    );

    /// Text-only conditioning stage, independent of image coordinates.
    pub mod text {
        use super::*;

        pub type Model = (T5, Clip);
        pub type Output = (Rows<f32, Text, Width<4096>>, image::Vector<Width<768>>);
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
    use super::*;

    /// Transformer plus learned-guidance conversion to training-timestep units.
    #[derive(DeviceSend)]
    pub struct Model<const GUIDED: bool> {
        /// Joint text/image latent predictor.
        pub transformer: FluxTransformer2DModel<Patches, Text, GUIDED>,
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
    pub unpatch: Unpatch<
        autoencoder_kl::Channels<16>,
        LatentHeight,
        LatentWidth,
        Width<2>,
        Width<2>,
        ChannelFirst,
    >,
    pub rescale: Rescale,
    pub decoder: Decoder,
    pub denormalize: Denormalize,
}

impl<I, U, R, D, O> Module<I> for Decode
where
    Unpatch<
        autoencoder_kl::Channels<16>,
        LatentHeight,
        LatentWidth,
        Width<2>,
        Width<2>,
        ChannelFirst,
    >: Module<I, Output = U>,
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
pub type Patches = Grid<LatentHeight, LatentWidth, Width<2>, Width<2>>;

/// Padded token count of the T5 conditioning sequence.
pub type Text = Tokens<512>;

/// Packed patch rows and their 64 features.
pub type SampleShape = m![{Symbol<Patches>}, {Symbol<Width<64>>}];

/// Caller-supplied starting noise in channel, row, column order.
pub type Noise = Image<autoencoder_kl::Channels<16>, LatentHeight, LatentWidth>;

/// Decoded RGB image clipped to [0, 1].
pub type Pixels = Image<
    autoencoder_kl::Channels<3>,
    Double<Double<Double<LatentHeight>>>,
    Double<Double<Double<LatentWidth>>>,
>;

/// Text features paired with rotary phases in text-then-image order.
pub type Condition<T = Text, P = Patches> = (Encoded<T>, Phases<P, T>);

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
pub type LatentHeight = autoencoder_kl::Height<64>;

/// Latent image column count before packing.
pub type LatentWidth = autoencoder_kl::Width<64>;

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
    type Output = rotary::Phases<R, Head>;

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::DEVICE;
    use furiosa_opt_std::prelude::Topology;
    use std::cell::RefCell;

    type Trace = RefCell<Vec<&'static str>>;

    struct Modulation<'t>(&'static str, ((i32, i32), (i32, i32)), &'t Trace);

    impl Module<&i32> for Modulation<'_> {
        type Output = ((i32, i32), (i32, i32));

        fn forward(&self, _: &mut Device, _: &i32) -> Self::Output {
            self.2.borrow_mut().push(self.0);
            self.1
        }
    }

    struct Norm<'t>(&'static str, &'t Trace);

    impl Module<(&i32, &i32)> for Norm<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, norm): (&i32, &i32)) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden + norm
        }
    }

    struct Mlp<'t>(&'static str, &'t Trace);

    impl Module<&i32> for Mlp<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, hidden: &i32) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden * 2
        }
    }

    struct Gate<'t>(&'static str, &'t Trace);

    impl Module<(&i32, &i32, &i32)> for Gate<'_> {
        type Output = i32;

        fn forward(&self, _: &mut Device, (hidden, branch, gate): (&i32, &i32, &i32)) -> i32 {
            self.1.borrow_mut().push(self.0);
            hidden + branch * gate
        }
    }

    struct Attention<'t>(&'t Trace);

    impl Module<(&(i32, i32), ())> for Attention<'_> {
        type Output = (i32, i32);

        fn forward(&self, _: &mut Device, ((left, right), ()): (&(i32, i32), ())) -> Self::Output {
            self.0.borrow_mut().push("attention");
            (left + right, left - right)
        }
    }

    struct Extra<'t>(&'t Trace);

    impl Module<(i32, (&i32, &i32, i32))> for Extra<'_> {
        type Output = i32;

        fn forward(
            &self,
            _: &mut Device,
            (hidden, (original, condition, extra)): (i32, (&i32, &i32, i32)),
        ) -> i32 {
            self.0.borrow_mut().push("extra");
            hidden + original + condition + extra
        }
    }

    /// Joint attention observes both normalized streams before either residual is updated.
    #[test]
    fn preserves_joint_updates() {
        let _lease = DEVICE.blocking_lock();
        let device = &mut crate::tests::open(Topology { chips: 1, pes: 8 });
        let trace = &RefCell::new(Vec::new());
        let model = Dual {
            streams: (
                Stream {
                    modulation: Modulation("left modulation", ((10, 2), (20, 3)), trace),
                    norms: [Norm("left norm", trace), Norm("left norm", trace)],
                    feedforward: Mlp("left mlp", trace),
                    gate: Gate("left gate", trace),
                },
                Stream {
                    modulation: Modulation("right modulation", ((30, 5), (40, 7)), trace),
                    norms: [Norm("right norm", trace), Norm("right norm", trace)],
                    feedforward: Mlp("right mlp", trace),
                    gate: Gate("right gate", trace),
                },
            ),
            attention: Attention(trace),
            extra: Extra(trace),
        };
        assert_eq!(model.forward(device, ((2, 3), (&1, ((), 4)))), (813, -970));
        assert_eq!(
            *trace.borrow(),
            [
                "left modulation",
                "right modulation",
                "left norm",
                "right norm",
                "attention",
                "left gate",
                "extra",
                "right gate",
                "left norm",
                "left mlp",
                "left gate",
                "right norm",
                "right mlp",
                "right gate",
            ]
        );
    }
}
