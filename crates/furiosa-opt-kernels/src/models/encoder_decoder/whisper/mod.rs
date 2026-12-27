//! Whisper, by published size: a [`Size`] fixes what its checkpoints declare, and the catalog
//! composition below the sizes encodes a spectrogram and decodes tokens against it.
//!
//! - Checkpoint names follow Transformers; framework audio preprocessing stays outside this model.
//! - The vocabulary projection `proj_out` is the decoder's token table: checkpoints do not store
//!   it.
//! - Every size normalizes with a 1e-5 epsilon, runs a GELU feed-forward and embeds tokens
//!   unscaled.

use super::CrossDecoder;
use crate::Module;
use crate::models::encoder::Unpositioned;
pub use crate::models::{Ids, ScalarTensor};
use crate::modules::{attention, feedforward, language, multimodal, transformer};
use crate::ops::functional::activation::Gelu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::Scale;
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::Attention;
use crate::ops::functional::attention::geometry;
pub use crate::ops::functional::attention::geometry::Vocabulary;
use crate::ops::functional::convolution::{Bias, Convolution, Temporal, Transpose};
use crate::ops::functional::embedding::Lookup;
use crate::ops::functional::embedding::gather::Gather;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::LayerNorm;
use furiosa_opt_std::prelude::*;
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
    language::ConditionedEmbedding<Frontend<M, W>, Embedding<S, W>, Add>,
    [EncoderLayer<W, I, H, A>; N],
    Norm<W>,
>;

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

type Embedding<Count, Width> = Lookup<HbmTensor<f32, m![1], m![Count, Width]>>;

type EncoderLayer<W, I, H, A> = transformer::PreNorm<
    attention::Full<Projection<W>, Attend<H>, Linear<W, W>>,
    Mlp<W, I, A>,
    Norm<W>,
    Add,
>;

pub type Projection<W> = attention::Projection<Query<W>, Linear<W, W, 0>, Linear<W, W>>;

/// Scaled query projection.
#[derive(DeviceSend)]
pub struct Query<W: AxisName> {
    pub projection: Linear<W, W>,
    pub scale: Scale,
}

impl<I, Projected, Out, W: AxisName> Module<I> for Query<W>
where
    Linear<W, W>: Module<I, Output = Projected>,
    Scale: for<'x> Module<&'x Projected, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let projected = self.projection.forward(&mut *device, input);
        self.scale.forward(device, &projected)
    }
}

/// F32 feature projection with zero or one bias vector.
pub type Linear<In, Out, const BIAS: usize = 1> =
    Affine<HbmTensor<f32, m![1], m![Out, In]>, [HbmTensor<f32, m![1], m![Out]>; BIAS]>;

type Attend<Heads> = Attention<PhantomData<Heads>, ScalarTensor>;

pub type Mlp<W, I, A> = feedforward::Mlp<Linear<W, I>, A, Linear<I, W>>;

/// Per-row layer normalization with placed affine parameters and epsilon.
pub type Norm<Width> = LayerNorm<HbmTensor<f32, m![1], m![Width]>, ScalarTensor>;

/// Normalized causal decoder with a bias-free vocabulary head.
pub type Decoder<V, W, P, I, H, A, const N: usize> =
    language::Readout<DecoderBody<V, W, P, I, H, A, N>, Linear<W, V, 0>>;

/// Position-embedded causal decoder reading projected spectrogram memory.
pub type DecoderBody<V, W, P, I, H, A, const N: usize> = decoder::Body<
    language::Normalized<
        language::Backbone<
            language::ConditionedEmbedding<Embedding<V, W>, Embedding<P, W>, Add>,
            [DecoderLayer<W, I, H, A>; N],
        >,
        Norm<W>,
    >,
>;

type DecoderLayer<W, I, H, A> =
    transformer::CrossLayer<SelfAttention<W, H>, CrossAttention<W, H>, Mlp<W, I, A>, Norm<W>, Add>;

type SelfAttention<W, H> =
    attention::Cached<Projection<W>, Unpositioned, Scatter, Gather, Attend<H>, Linear<W, W>>;

type CrossAttention<W, H> =
    attention::Cross<Query<W>, SourceKeyValue<W>, Scatter, Gather, Attend<H>, Linear<W, W>>;

/// Projects encoded spectrogram frames into cross-attention keys and values.
#[derive(DeviceSend)]
pub struct SourceKeyValue<W: AxisName> {
    pub key: Linear<W, W, 0>,
    pub value: Linear<W, W>,
}

impl<'x, X, K, V, W: AxisName> Module<&'x X> for SourceKeyValue<W>
where
    Linear<W, W, 0>: Module<&'x X, Output = K>,
    Linear<W, W>: Module<&'x X, Output = V>,
{
    type Output = (K, V);

    fn forward(&self, device: &mut Device, input: &'x X) -> (K, V) {
        let key = self.key.forward(&mut *device, input);
        let value = self.value.forward(device, input);
        (key, value)
    }
}

/// Frame- or token-major F32 feature rows.
pub type Rows<Width, Count> = HbmTensor<f32, m![1], m![Count, Width]>;

/// Additive query/key attention mask.
pub type Mask<Queries, Keys> = HbmTensor<f32, m![1], m![Queries, Keys]>;

axes![Kernel = 3];

/// A published Whisper checkpoint size, by its hub spelling: `"tiny"` is openai/whisper-tiny,
/// `"tiny.en"` its English-only vocabulary.
pub struct Size<const N: &'static str>;

/// A published size of Whisper: its axes and the config values its type fixes.
pub trait Geometry {
    /// Features of a row: `d_model`.
    type Hidden: AxisName;
    /// Features of the feed-forward: `encoder_ffn_dim` and `decoder_ffn_dim`.
    type Intermediate: AxisName;
    /// Attention heads of a layer: `encoder_attention_heads` and `decoder_attention_heads`.
    type Heads: AxisName;
    /// Rows of the decoder's token table and of the head: `vocab_size`.
    type Vocabulary: AxisName;
    /// Channels of a spectrogram frame: `num_mel_bins`.
    type Mels: AxisName;
    /// Rows of the encoder's position table, one a frame after the strided convolution:
    /// `max_source_positions`.
    type Frames: AxisName;
    /// Rows of the decoder's position table: `max_target_positions`.
    type Positions: AxisName;

    /// The hub spelling of the size, as `"tiny.en"`.
    const SIZE: &'static str;
    /// `encoder_layers`.
    const LAYERS: usize;
    /// `decoder_layers`.
    const DECODER_LAYERS: usize;
}

axes![Heads = 6, Mels = 80, Frames = 1500, Positions = 448];

impl Geometry for Size<"tiny"> {
    type Hidden = geometry::Hidden<384>;
    type Intermediate = swiglu::Intermediate<1536>;
    type Heads = Heads;
    type Vocabulary = Vocabulary<51865>;
    type Mels = Mels;
    type Frames = Frames;
    type Positions = Positions;

    const SIZE: &'static str = "tiny";
    const LAYERS: usize = 4;
    const DECODER_LAYERS: usize = 4;
}

impl Geometry for Size<"tiny.en"> {
    type Hidden = geometry::Hidden<384>;
    type Intermediate = swiglu::Intermediate<1536>;
    type Heads = Heads;
    type Vocabulary = Vocabulary<51864>;
    type Mels = Mels;
    type Frames = Frames;
    type Positions = Positions;

    const SIZE: &'static str = "tiny.en";
    const LAYERS: usize = 4;
    const DECODER_LAYERS: usize = 4;
}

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
    Write,
    Read,
    Attend,
    Project,
    CrossQuery,
    CrossKeyValue,
    CrossWrite,
    CrossRead,
    CrossAttend,
    CrossProject,
    Mlp,
    Norm,
    Add,
    Head,
    const ENCODER_DEPTH: usize,
    const DECODER_DEPTH: usize,
> = multimodal::EncoderDecoder<
    language::Encoder<
        EncoderSpectrogram,
        [transformer::PreNorm<
            attention::Full<EncoderQkv, EncoderAttend, EncoderProject>,
            EncoderMlp,
            EncoderNorm,
            EncoderAdd,
        >; ENCODER_DEPTH],
        EncoderHead,
    >,
    CrossDecoder<
        Embedding,
        transformer::CrossLayer<
            attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
            attention::Cross<
                CrossQuery,
                CrossKeyValue,
                CrossWrite,
                CrossRead,
                CrossAttend,
                CrossProject,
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
