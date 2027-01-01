//! Whisper: encodes a spectrogram and decodes tokens against it.
//!
//! - Checkpoint names follow Transformers; framework audio preprocessing stays outside this model.
//! - The vocabulary projection `proj_out` is the decoder's token table: checkpoints do not store
//!   it.
//! - Norms have a 1e-5 epsilon, the feed-forward is GELU and token embeddings are unscaled.

use super::CrossDecoder;
use crate::Module;
use crate::functional::convolution::{Bias, Temporal};
use crate::modules::activation::Gelu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::convolution::Convolution;
use crate::modules::elementwise::Add;
use crate::modules::linear;
use crate::modules::normalization::LayerNorm;
use crate::modules::{attention, feedforward, language, multimodal, transformer};
use crate::tensor::{memory::Rows, prelude::*, scalar::Scalar};
use std::marker::PhantomData;

pub mod decoder;
pub mod encoder;

/// Spectrogram encoder with conditional token generation: the env is the step's self and source
/// masks, a decoder layer's slot its self and cross attentions' state.
pub type Model<
    V,
    W,
    M,
    S,
    P,
    EncoderIntermediate,
    DecoderIntermediate,
    EncoderHeads,
    DecoderHeads,
    A,
    const E: usize,
    const D: usize,
> = multimodal::EncoderDecoder<
    Encoder<M, W, S, EncoderIntermediate, EncoderHeads, A, E>,
    Decoder<V, W, P, DecoderIntermediate, DecoderHeads, A, D>,
>;

/// Convolutional spectrogram embedding followed by unmasked encoder layers.
pub type Encoder<M, W, S, I, H, A, const N: usize> = encoder::Encoder<
    SummedEmbedding<Frontend<M, W>, Embedding<S, W>, Add>,
    [EncoderLayer<W, I, H, A>; N],
    Norm<W>,
>;

/// Adds a positional embedding to an input embedding.
#[derive(DeviceSend)]
pub struct SummedEmbedding<Embedding, Position, Add> {
    pub embedding: Embedding,
    pub position: Position,
    pub add: Add,
}

impl<I, J, X, Y, O, Embedding, Position, Add> Module<(I, J)>
    for SummedEmbedding<Embedding, Position, Add>
where
    Embedding: Module<I, Output = X>,
    Position: Module<J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, position): (I, J)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let position = self.position.forward(&mut *device, position);
        self.add.forward(device, (&hidden, &position))
    }
}

impl<I, J, X, Y, O, Embedding, Position, Add> Module<&(I, J)>
    for SummedEmbedding<Embedding, Position, Add>
where
    Embedding: for<'x> Module<&'x I, Output = X>,
    Position: for<'x> Module<&'x J, Output = Y>,
    Add: for<'a, 'b> Module<(&'a X, &'b Y), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, position): &(I, J)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let position = self.position.forward(&mut *device, position);
        self.add.forward(device, (&hidden, &position))
    }
}

/// Two temporal convolutions with GELU activations, transposed to frame-major rows.
#[derive(DeviceSend)]
pub struct Frontend<M: AxisName, W: AxisName> {
    pub conv1: Convolution<Temporal<M, W, Kernel>, Bias<W, m![1]>>,
    pub conv2: Convolution<Temporal<W, W, Kernel>, Bias<W, m![1]>, 2>,
}

impl<I, Conv1Out, Act1Out, Conv2Out, Act2Out, Out, M: AxisName, W: AxisName> Module<I>
    for Frontend<M, W>
where
    Convolution<Temporal<M, W, Kernel>, Bias<W, m![1]>>: Module<I, Output = Conv1Out>,
    Gelu: for<'x> Module<&'x Conv1Out, Output = Act1Out>
        + for<'x> Module<&'x Conv2Out, Output = Act2Out>,
    Convolution<Temporal<W, W, Kernel>, Bias<W, m![1]>, 2>:
        for<'x> Module<&'x Act1Out, Output = Conv2Out>,
    Transpose: for<'x> Module<&'x Act2Out, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let hidden = self.conv1.forward(&mut *device, input);
        let hidden = Gelu.forward(&mut *device, &hidden);
        let hidden = self.conv2.forward(&mut *device, &hidden);
        let hidden = Gelu.forward(&mut *device, &hidden);
        Transpose.forward(device, &hidden)
    }
}

type Embedding<Count, Width> =
    language::Embedding<Count, Width, m![1], HbmTensor<f32, m![1], m![Count, Width]>>;

type EncoderLayer<W, I, H, A> = transformer::PreNorm<
    attention::Attention<Projection<W>, Attend<H>, Linear<W, W>, "out_proj">,
    Mlp<W, I, A>,
    Norm<W>,
    Add,
>;

pub type Projection<W> = attention::Projection<Query<W>, Linear<W, W, 0>, Linear<W, W>>;

/// Scaled query projection.
#[derive(DeviceSend)]
pub struct Query<W: AxisName> {
    pub projection: Linear<W, W>,
    pub scale: Scalar<f32>,
}

impl<R: AxisName, W: AxisName> Module<&Rows<f32, R, W>> for Query<W> {
    type Output = Rows<f32, R, W>;

    fn forward(&self, device: &mut Device, input: &Rows<f32, R, W>) -> Self::Output {
        let _projected = self.projection.forward(device, input);
        todo!("NPU scaling by an unpadded scalar")
    }
}

/// F32 feature projection with zero or one bias vector.
pub type Linear<In, Out, const BIAS: usize = 1> =
    linear::Linear<HbmTensor<f32, m![1], m![Out, In]>, [HbmTensor<f32, m![1], m![Out]>; BIAS]>;

type Attend<Heads> = DotProduct<PhantomData<Heads>, Scalar<f32>>;

pub type Mlp<W, I, A> = feedforward::Mlp<Linear<W, I>, A, Linear<I, W>>;

/// Per-row layer normalization with placed affine parameters and epsilon.
pub type Norm<Width> = LayerNorm<HbmTensor<f32, m![1], m![Width]>, Scalar<f32>>;

/// Normalized causal decoder with a bias-free vocabulary head.
pub type Decoder<V, W, P, I, H, A, const N: usize> =
    language::Readout<DecoderBody<V, W, P, I, H, A, N>, Linear<W, V, 0>>;

/// Position-embedded causal decoder reading projected spectrogram memory.
pub type DecoderBody<V, W, P, I, H, A, const N: usize> = decoder::Body<
    language::Backbone<
        SummedEmbedding<Embedding<V, W>, Embedding<P, W>, Add>,
        [DecoderLayer<W, I, H, A>; N],
        Norm<W>,
    >,
>;

type DecoderLayer<W, I, H, A> =
    transformer::CrossLayer<SelfAttention<W, H>, CrossAttention<W, H>, Mlp<W, I, A>, Norm<W>, Add>;

type SelfAttention<W, H> = attention::Attention<Projection<W>, Attend<H>, Linear<W, W>>;

type CrossAttention<W, H> =
    attention::Attention<Query<W>, Attend<H>, Linear<W, W>, "o_proj", (), SourceKeyValue<W>>;

/// Projects encoded spectrogram frames into cross-attention keys and values.
#[derive(DeviceSend)]
pub struct SourceKeyValue<W: AxisName> {
    pub k_proj: Linear<W, W, 0>,
    pub v_proj: Linear<W, W>,
}

impl<'x, X, K, V, W: AxisName> Module<&'x X> for SourceKeyValue<W>
where
    Linear<W, W, 0>: Module<&'x X, Output = K>,
    Linear<W, W>: Module<&'x X, Output = V>,
{
    type Output = (K, V);

    fn forward(&self, device: &mut Device, input: &'x X) -> (K, V) {
        let key = self.k_proj.forward(&mut *device, input);
        let value = self.v_proj.forward(device, input);
        (key, value)
    }
}

/// Additive query/key attention mask.
pub type Mask<Queries, Keys> = HbmTensor<f32, m![1], m![Queries, Keys]>;

axes![Kernel = 3];

/// Source: vLLM `vllm/model_executor/models/whisper.py`.
pub type WhisperForConditionalGeneration<
    EncoderSpectrogram,
    EncoderQkv,
    EncoderAttend,
    EncoderProject,
    EncoderMlp,
    EncoderNorm,
    EncoderAdd,
    EncoderHead,
    Embedding,
    Qkv,
    Position,
    Attend,
    Project,
    CrossQuery,
    CrossKeyValue,
    CrossAttend,
    CrossProject,
    Mlp,
    Norm,
    Add,
    Head,
    const ENCODER_DEPTH: usize,
    const DECODER_DEPTH: usize,
> = multimodal::EncoderDecoder<
    language::Readout<
        language::Backbone<
            EncoderSpectrogram,
            [transformer::PreNorm<
                attention::Attention<EncoderQkv, EncoderAttend, EncoderProject, "out_proj">,
                EncoderMlp,
                EncoderNorm,
                EncoderAdd,
            >; ENCODER_DEPTH],
        >,
        EncoderHead,
    >,
    CrossDecoder<
        Embedding,
        transformer::CrossLayer<
            attention::Attention<Qkv, Attend, Project, "o_proj", Position>,
            attention::Attention<
                CrossQuery,
                CrossAttend,
                CrossProject,
                "o_proj",
                (),
                CrossKeyValue,
            >,
            Mlp,
            Norm,
            Add,
        >,
        Norm,
        Head,
        DECODER_DEPTH,
    >,
>;

/// Convert channel-first temporal features into contiguous feature rows.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct Transpose;

impl<C: AxisName, T: AxisName> Module<&HbmTensor<f32, m![1], m![C, T]>> for Transpose {
    type Output = HbmTensor<f32, m![1], m![T, C]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], m![C, T]>) -> Self::Output {
        todo!("NPU transpose from channel-first temporal features to contiguous feature rows")
    }
}
