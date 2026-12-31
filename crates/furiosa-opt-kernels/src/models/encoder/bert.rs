//! Bidirectional token encoding with separately callable, rowwise prediction heads.

use crate::Module;
use crate::modules::activation::{Gelu, Tanh};
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Convert as Cast};
use crate::modules::identity::{First, Identity};
use crate::modules::indexing::Gather;
use crate::modules::language::Lookup;
use crate::modules::linear::Affine;
use crate::modules::normalization::LayerNorm;
use crate::modules::{attention, feedforward, language};
use crate::tensor::memory::Transfer;
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::Device;
use furiosa_opt_std::prelude::DeviceSend;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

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

/// The layers' attention reads the operands' bias in its context.
impl<'x, Embedding, Layer, Tokens, Width: AxisName, Count: AxisName, const LAYERS: usize>
    Module<&'x Operands<Tokens, Count>> for Encoder<Embedding, [Layer; LAYERS]>
where
    Embedding:
        Module<(&'x Tokens, &'x Ids<Count>, &'x Ids<Count>), Output = Rows<bf16, Count, Width>>,
    Layer: for<'c> Module<
            (
                Rows<bf16, Count, Width>,
                &'c attention::Context<&'static (), (), &'x Bias<Count>>,
            ),
            Output = Rows<bf16, Count, Width>,
        >,
{
    type Output = Rows<bf16, Count, Width>;

    fn forward(&self, device: &mut Device, input: &'x Operands<Tokens, Count>) -> Self::Output {
        let hidden = self.embedding.forward(
            &mut *device,
            (&input.tokens, &input.positions, &input.segments),
        );
        let context = attention::Context {
            positions: &(),
            write: (),
            read: &input.bias,
        };
        self.layers.forward(device, (hidden, &context))
    }
}

pub type Embeddings<Vocabulary, Positions, Segments, Width> = SummedEmbeddings<
    Embedding<Vocabulary, Width>,
    Embedding<Positions, Width>,
    Embedding<Segments, Width>,
    Add,
    Norm<Width>,
>;

pub type Embedding<Vocabulary, Width> = Lookup<HbmTensor<bf16, m![1], m![Vocabulary, Width]>>;

pub type Norm<Width, D = bf16> = LayerNorm<HbmTensor<D, m![1], m![Width]>, Scalar<f32>>;

pub type Layer<Width, Intermediate, Heads> = PostNorm<
    attention::Attention<
        attention::Positioned<attention::Projection<Linear<Width, Width>>, First>,
        Identity,
        DotProduct<PhantomData<Heads>, Scalar<f32>>,
        Linear<Width, Width>,
        "out_proj",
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
    pub head: PredictionHead<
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
    PredictionHead<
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
    Encoder<Embedding, [PostNorm<Attention, Mlp, Norm, Norm, Add>; DEPTH]>;

/// Source: vLLM `vllm/model_executor/models/bert.py`.
pub type BertModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, Pool, const DEPTH: usize> =
    language::Pooler<
        BertBody<
            Embedding,
            attention::Attention<Qkv, Identity, Attend, Project, "out_proj">,
            Mlp,
            Norm,
            Add,
            DEPTH,
        >,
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
    BertBody<
        Embedding,
        attention::Attention<Qkv, Identity, Attend, Project, "out_proj">,
        Mlp,
        Norm,
        Add,
        DEPTH,
    >,
    PredictionHead<Projection, Activation, HeadNorm, Vocabulary>,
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
    BertBody<
        Embedding,
        attention::Attention<Qkv, Identity, Attend, Project, "out_proj">,
        Mlp,
        Norm,
        Add,
        DEPTH,
    >,
    Classify,
>;

/// Projects hidden features, applies an activation and normalization, then computes logits.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct PredictionHead<Projection, Activation, Norm, Head> {
    pub projection: Projection,
    pub activation: Activation,
    pub norm: Norm,
    pub head: Head,
}

impl<I, P, A, N, O, Projection, Activation, Norm, Head> Module<I>
    for PredictionHead<Projection, Activation, Norm, Head>
where
    Projection: Module<I, Output = P>,
    Activation: for<'p> Module<&'p P, Output = A>,
    Norm: for<'a> Module<&'a A, Output = N>,
    Head: for<'n> Module<&'n N, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        let activated = self.activation.forward(&mut *device, &projected);
        let normalized = self.norm.forward(&mut *device, &activated);
        self.head.forward(device, &normalized)
    }
}

/// Sums token, segment and position embeddings in a shared hidden space, then normalizes.
#[derive(DeviceSend)]
pub struct SummedEmbeddings<Token, Position, Segment, Add, Norm> {
    pub token: Token,
    pub position: Position,
    pub segment: Segment,
    pub add: Add,
    pub norm: Norm,
}

impl<I, J, K, X, O, Token, Position, Segment, Add, Norm> Module<(I, J, K)>
    for SummedEmbeddings<Token, Position, Segment, Add, Norm>
where
    Token: Module<I, Output = X>,
    Position: Module<J, Output = X>,
    Segment: Module<K, Output = X>,
    Add: for<'a, 'b> Module<(&'a X, &'b X), Output = X>,
    Norm: for<'x> Module<&'x X, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (tokens, positions, segments): (I, J, K)) -> O {
        let tokens = self.token.forward(&mut *device, tokens);
        let positions = self.position.forward(&mut *device, positions);
        let segments = self.segment.forward(&mut *device, segments);
        let hidden = self.add.forward(&mut *device, (&tokens, &segments));
        let hidden = self.add.forward(&mut *device, (&hidden, &positions));
        self.norm.forward(device, &hidden)
    }
}

/// Normalizes each residual sum after attention and after feed-forward. Each child reads under the
/// names its family gives it, as an encoder's checkpoint nests a sum's norm in its branch.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
    pub attention: Attention,
    pub attention_add: Add,
    pub attention_norm: AttentionNorm,
    pub feedforward: FeedForward,
    pub feedforward_add: Add,
    pub feedforward_norm: FeedForwardNorm,
}

impl<X, A, AS, H, F, FS, O, Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add, Ctx>
    Module<(X, Ctx)> for PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    Attention: for<'x> Module<(&'x X, Ctx), Output = A>,
    AttentionNorm: for<'a> Module<&'a AS, Output = H>,
    FeedForward: for<'h> Module<&'h H, Output = F>,
    FeedForwardNorm: for<'f> Module<&'f FS, Output = O>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = AS>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = FS>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, ctx): (X, Ctx)) -> O {
        let branch = self.attention.forward(&mut *device, (&input, ctx));
        let summed = self.attention_add.forward(&mut *device, (&input, &branch));
        let hidden = self.attention_norm.forward(&mut *device, &summed);
        let branch = self.feedforward.forward(&mut *device, &hidden);
        let summed = self
            .feedforward_add
            .forward(&mut *device, (&hidden, &branch));
        self.feedforward_norm.forward(device, &summed)
    }
}

impl<
    's,
    X,
    A,
    AS,
    H,
    F,
    FS,
    O,
    AttentionState,
    Attention,
    FeedForward,
    AttentionNorm,
    FeedForwardNorm,
    Add,
    Env,
> Module<(X, Env, &'s mut AttentionState)>
    for PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
where
    Attention: for<'x> Module<(&'x X, Env, &'s mut AttentionState), Output = A>,
    AttentionNorm: for<'a> Module<&'a AS, Output = H>,
    FeedForward: for<'h> Module<&'h H, Output = F>,
    FeedForwardNorm: for<'f> Module<&'f FS, Output = O>,
    Add: for<'x, 'a> Module<(&'x X, &'a A), Output = AS>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = FS>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (X, Env, &'s mut AttentionState),
    ) -> O {
        let branch = self
            .attention
            .forward(&mut *device, (&input, env, attention));
        let summed = self.attention_add.forward(&mut *device, (&input, &branch));
        let hidden = self.attention_norm.forward(&mut *device, &summed);
        let branch = self.feedforward.forward(&mut *device, &hidden);
        let summed = self
            .feedforward_add
            .forward(&mut *device, (&hidden, &branch));
        self.feedforward_norm.forward(device, &summed)
    }
}
