//! Bidirectional token encoding with separately callable, rowwise prediction heads.

use super::Unpositioned;
use crate::Module;
pub use crate::models::{Ids, Scalar};
use crate::modules::{attention, feedforward, language, transformer};
use crate::ops::attention::Attention;
use crate::ops::index::gather::Gather;
use crate::ops::{
    embedding::Lookup,
    linear::Affine,
    normalization::LayerNorm,
    pointwise::{
        activation::{Activation, Gelu, Tanh},
        add::Add,
        cast::Convert as Cast,
    },
};
use furiosa_opt_std::prelude::*;
use std::{collections::BTreeMap, io, marker::PhantomData, num::NonZeroUsize};

/// A pooler consumes rows selected by the caller; it does not select CLS implicitly.
pub enum Model<Body, Pooler, Classifier, TokenClassifier, MaskedHead> {
    /// Token features without a prediction head.
    Encoder(Body),
    /// Caller-selected rows transformed by the pooler.
    Pooling(language::Pooler<Body, Pooler>),
    /// Sequence-label logits for caller-selected rows.
    Classification(language::Pooler<Body, Classifier>),
    /// Label logits for every token row.
    TokenClassification(language::Readout<Body, TokenClassifier>),
    /// Vocabulary logits for every token row.
    Masked(language::Readout<Body, MaskedHead>),
}

/// Encoder and supported heads at one checkpoint geometry.
pub type Configured<
    Vocabulary,
    Positions,
    Segments,
    Width,
    Intermediate,
    Heads,
    Labels,
    const LAYERS: usize,
> = Model<
    Body<Vocabulary, Positions, Segments, Width, Intermediate, Heads, LAYERS>,
    Selected<Pooler<Width>>,
    Selected<Classifier<Width, Labels>>,
    TokenClassifier<Width, Labels>,
    MaskedHead<Width, Vocabulary>,
>;

/// Encoder specialized to checkpoint vocabulary, positions, segments and layer dimensions.
pub type Body<Vocabulary, Positions, Segments, Width, Intermediate, Heads, const LAYERS: usize> =
    Encoder<
        Embeddings<Vocabulary, Positions, Segments, Width>,
        [Layer<Width, Intermediate, Heads>; LAYERS],
    >;

/// Token, position and segment embedding followed by bidirectional encoder layers.
#[derive(DeviceSend)]
pub struct Encoder<Embedding, Layers> {
    /// Combined token, position and segment embedding with normalization.
    pub embedding: Embedding,
    /// Ordered bidirectional attention and feed-forward layers.
    pub layers: Layers,
}

/// The layers' attention reads the operands' bias in its context; the state holds one slot a layer.
impl<
    's,
    'x,
    Embedding,
    Layer,
    LayerState,
    Tokens,
    Width: AxisName,
    Count: AxisName,
    const LAYERS: usize,
> Module<(&'x Operands<Tokens, Count>, &'s mut [LayerState; LAYERS])>
    for Encoder<Embedding, [Layer; LAYERS]>
where
    Embedding: Module<(&'x Tokens, &'x Ids<Count>, &'x Ids<Count>), Output = Rows<Width, Count>>,
    Layer: for<'c> Module<
            (
                Rows<Width, Count>,
                &'c attention::Context<&'static (), (), &'x Bias<Count>>,
                &'s mut LayerState,
            ),
            Output = Rows<Width, Count>,
        >,
{
    type Output = Rows<Width, Count>;

    fn forward(
        &self,
        device: &mut Device,
        (input, layers): (&'x Operands<Tokens, Count>, &'s mut [LayerState; LAYERS]),
    ) -> Self::Output {
        let hidden = self.embedding.forward(
            &mut *device,
            (&input.tokens, &input.positions, &input.segments),
        );
        let context = attention::Context {
            positions: &(),
            write: (),
            read: &input.bias,
        };
        self.layers.forward(device, (hidden, &context, layers))
    }
}

impl<'x, Embedding, Layer, Tokens, Width: AxisName, Count: AxisName, const LAYERS: usize>
    Module<&'x Operands<Tokens, Count>> for Encoder<Embedding, [Layer; LAYERS]>
where
    Self: for<'s> Module<
            (&'x Operands<Tokens, Count>, &'s mut [(); LAYERS]),
            Output = Rows<Width, Count>,
        >,
{
    type Output = Rows<Width, Count>;

    fn forward(&self, device: &mut Device, input: &'x Operands<Tokens, Count>) -> Self::Output {
        self.forward(device, (input, &mut [(); LAYERS]))
    }
}

pub type Embeddings<Vocabulary, Positions, Segments, Width> = language::Embeddings<
    Embedding<Vocabulary, Width>,
    Embedding<Positions, Width>,
    Embedding<Segments, Width>,
    Add,
    Norm<Width>,
>;

pub type Embedding<Vocabulary, Width> = Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>;

pub type Norm<Width, D = bf16> = LayerNorm<HbmTensor<D, m![1], m![Width]>, Scalar>;

pub type Layer<Width, Intermediate, Heads> = transformer::PostNorm<
    attention::Full<
        attention::Positioned<attention::Projection<Linear<Width, Width>>, Unpositioned>,
        Attention<PhantomData<Heads>, Scalar>,
        Linear<Width, Width>,
    >,
    feedforward::Mlp<Linear<Width, Intermediate>, Gelu, Linear<Intermediate, Width>>,
    Norm<Width>,
    Norm<Width>,
    Add,
>;

pub type Linear<In, Out, D = bf16> =
    Affine<HbmTensor<D, m![1], m![Out, In]>, [HbmTensor<D, m![1], m![Out]>; 1]>;

/// Caller-selected feature rows passed to a sequence head.
pub type Selected<Head> = language::SequenceHead<Gather, Head>;

/// F32 dense projection and tanh applied to selected rows.
#[derive(DeviceSend)]
pub struct Pooler<Width: AxisName> {
    pub cast: Cast<f32>,
    pub dense: Linear<Width, Width, f32>,
    pub activation: Tanh,
}

impl<I, CastOut, DenseOut, Out, Width: AxisName> Module<I> for Pooler<Width>
where
    Cast<f32>: Module<I, Output = CastOut>,
    Linear<Width, Width, f32>: for<'x> Module<&'x CastOut, Output = DenseOut>,
    Tanh: for<'x> Module<&'x DenseOut, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let cast = self.cast.forward(&mut *device, input);
        let dense = self.dense.forward(&mut *device, &cast);
        self.activation.forward(device, &dense)
    }
}

/// Pooled rows projected to sequence-label logits.
#[derive(DeviceSend)]
pub struct Classifier<Width: AxisName, Labels: AxisName> {
    pub pooler: Pooler<Width>,
    pub head: Linear<Width, Labels, f32>,
}

impl<I, Pooled, Out, Width: AxisName, Labels: AxisName> Module<I> for Classifier<Width, Labels>
where
    Pooler<Width>: Module<I, Output = Pooled>,
    Linear<Width, Labels, f32>: for<'x> Module<&'x Pooled, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let pooled = self.pooler.forward(&mut *device, input);
        self.head.forward(device, &pooled)
    }
}

/// Every token row projected to F32 label logits.
#[derive(DeviceSend)]
pub struct TokenClassifier<Width: AxisName, Labels: AxisName> {
    pub cast: Cast<f32>,
    pub head: Linear<Width, Labels, f32>,
}

impl<I, CastOut, Out, Width: AxisName, Labels: AxisName> Module<I>
    for TokenClassifier<Width, Labels>
where
    Cast<f32>: Module<I, Output = CastOut>,
    Linear<Width, Labels, f32>: for<'x> Module<&'x CastOut, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let cast = self.cast.forward(&mut *device, input);
        self.head.forward(device, &cast)
    }
}

/// Dense GELU and normalization followed by vocabulary logits for each token.
#[derive(DeviceSend)]
pub struct MaskedHead<Width: AxisName, Vocabulary: AxisName> {
    pub cast: Cast<f32>,
    pub head: language::MaskedHead<
        Linear<Width, Width, f32>,
        Gelu,
        Norm<Width, f32>,
        Linear<Width, Vocabulary, f32>,
    >,
}

impl<I, CastOut, Out, Width: AxisName, Vocabulary: AxisName> Module<I>
    for MaskedHead<Width, Vocabulary>
where
    Cast<f32>: Module<I, Output = CastOut>,
    language::MaskedHead<
        Linear<Width, Width, f32>,
        Gelu,
        Norm<Width, f32>,
        Linear<Width, Vocabulary, f32>,
    >: for<'x> Module<&'x CastOut, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let cast = self.cast.forward(&mut *device, input);
        self.head.forward(device, &cast)
    }
}

/// Row-major token features, with BF16 storage by default.
pub type Rows<Width, Count, D = bf16> = HbmTensor<D, m![1], m![Count, Width]>;

/// Additive attention mask indexed by query row and key row.
pub type Bias<Count> = HbmTensor<f32, m![1], m![Count, Count]>;

/// Token indices and additive visibility shared by the encoder layers.
#[derive(DeviceSend)]
pub struct Operands<Tokens, Count: AxisName> {
    /// Token lookup input, or features accepted by the selected embedding.
    pub tokens: Tokens,
    /// Absolute position indices per token.
    pub positions: Ids<Count>,
    /// Token-type indices per token.
    pub segments: Ids<Count>,
    /// Additive attention mask, indexed by query and key row.
    pub bias: Bias<Count>,
}

/// Prediction contract selected by the checkpoint's caller.
#[derive(Clone, Copy)]
pub enum Head {
    /// Hidden features, with a pooler when its checkpoint weights exist.
    Hidden,
    /// Masked-token vocabulary logits.
    Masked,
    /// Sequence-label logits from caller-selected rows.
    SequenceClassification,
    /// Per-token label logits.
    TokenClassification,
}

pub(super) type BertBody<Embedding, Attention, Mlp, Norm, Add, const DEPTH: usize> =
    Encoder<Embedding, [transformer::PostNorm<Attention, Mlp, Norm, Norm, Add>; DEPTH]>;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, Pool, const DEPTH: usize> =
    language::Pooler<
        BertBody<Embedding, attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add, DEPTH>,
        Pool,
    >;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertForMaskedLM<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Projection,
    Activation,
    HeadNorm,
    Vocabulary,
    const DEPTH: usize,
> = language::Readout<
    BertBody<Embedding, attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add, DEPTH>,
    language::MaskedHead<Projection, Activation, HeadNorm, Vocabulary>,
>;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertForSequenceClassification<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    const DEPTH: usize,
> = BertModel<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    language::SequenceHead<Pool, Score>,
    DEPTH,
>;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertForTokenClassification<
    Embedding,
    Qkv,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Classify,
    const DEPTH: usize,
> = language::Readout<
    BertBody<Embedding, attention::Full<Qkv, Attend, Project>, Mlp, Norm, Add, DEPTH>,
    Classify,
>;
