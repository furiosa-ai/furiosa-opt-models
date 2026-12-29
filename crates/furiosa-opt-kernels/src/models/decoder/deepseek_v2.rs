//! DeepSeek-V2, by published size: a size's [`Geometry`] declares its dimensions.
//!
//! - Every size's attention is latent: keys and values are read from one compressed row a token
//!   ([`Latent`]) and a shared rotated key ([`Rotary`]).
//! - Its first layer's feed-forward is dense; every later one routes each row to 6 of 64 SwiGLU
//!   experts, weighed by their router probabilities as they are, beside two shared experts.
//! - [`Model`] is over the [`AXK1ForCausalLM`] template.

use crate::Module;
use crate::models::decoder::Geometry;
use crate::models::decoder::mixtral::TopKRouter;
use crate::modules::feedforward::moe::Reduce;
use crate::modules::feedforward::moe::TopK;
use crate::modules::{attention, feedforward, feedforward::glu::Glu};
use crate::modules::{language, transformer};
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add;
use crate::ops::functional::activation::elementwise::multiply::Multiply;
use crate::ops::functional::activation::swiglu;
use crate::ops::functional::attention::geometry;
use crate::ops::functional::attention::table::ByteOffset;
use crate::ops::functional::embedding;
use crate::ops::functional::{
    attention::{geometry::QueryGroups, latent},
    linear::{Affine, Experts},
    normalization::RmsNorm,
    rotary,
};
use crate::tensor::Weight;
use crate::tensor::axis::Single;
use crate::tensor::mapping::Reshape;
use crate::tensor::mapping::Split;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Model = AXK1ForCausalLM<
    Embedding,
    Projection,
    latent::Scatter,
    Attend,
    Output,
    Mlp<DenseWidth>,
    Router,
    ExpertMlp,
    Reduce,
    Mlp<SharedWidth>,
    add::Add,
    Norm,
    Linear<Hidden, Vocabulary>,
    DENSE_LAYERS,
    { LAYERS - DENSE_LAYERS },
>;

pub type Body = Model::Body;

pub type Head = Model::Head;

#[derive(DeviceSend)]
pub struct OffsetEmbedding<Hidden, Table> {
    pub table: Table,
    pub hidden: PhantomData<Hidden>,
}

impl<I, Offset, O, Hidden, Table> Module<I> for OffsetEmbedding<Hidden, Table>
where
    Hidden: AxisName,
    ByteOffset<bf16, m![Hidden]>: Module<I, Output = Offset>,
    Table: for<'o> Module<&'o Offset, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let index = ByteOffset::<bf16, m![Hidden]>::default().forward(&mut *device, input);
        self.table.forward(device, &index)
    }
}

#[derive(DeviceSend)]
pub struct SplitQuery<Projection, View, Content, Rotary> {
    pub projection: Projection,
    pub axes: PhantomData<(View, Content, Rotary)>,
}

impl<I, Projected, Viewed, O, Projection, View, Content, Rotary> Module<I>
    for SplitQuery<Projection, View, Content, Rotary>
where
    Projection: Module<I, Output = Projected>,
    Reshape<View>: Module<Projected, Output = Viewed>,
    Split<Content, Rotary>: for<'v> Module<&'v Viewed, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        let viewed = Reshape::<View>::default().forward(&mut *device, projected);
        Split::<Content, Rotary>::new().forward(device, &viewed)
    }
}

#[derive(DeviceSend)]
pub struct SplitKeyValue<Hidden, Matrix, Latent, Rotary> {
    pub matrix: Matrix,
    pub axes: PhantomData<(Hidden, Latent, Rotary)>,
}

impl<I, Row, Combined, O, Hidden, Matrix, Latent, Rotary> Module<I>
    for SplitKeyValue<Hidden, Matrix, Latent, Rotary>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Output = Row>,
    Matrix: for<'r> Module<&'r Row, Output = Combined>,
    Split<Latent, Rotary>: for<'c> Module<&'c Combined, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let row = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let combined = self.matrix.forward(&mut *device, &row);
        Split::<Latent, Rotary>::new().forward(device, &combined)
    }
}

#[derive(DeviceSend)]
pub struct LatentOutput<Value, Projection> {
    pub value: Value,
    pub projection: Projection,
}

impl<I, Expanded, O, Value, Projection> Module<I> for LatentOutput<Value, Projection>
where
    Value: Module<I, Output = Expanded>,
    Projection: for<'e> Module<&'e Expanded, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let expanded = self.value.forward(&mut *device, input);
        self.projection.forward(device, &expanded)
    }
}

#[derive(DeviceSend)]
pub struct RowMlp<Hidden, FeedForward> {
    pub feedforward: FeedForward,
    pub hidden: PhantomData<Hidden>,
}

impl<I, Row, OutRow, O, Hidden, FeedForward> Module<I> for RowMlp<Hidden, FeedForward>
where
    Hidden: AxisName,
    Reshape<m![Single, Hidden]>: Module<I, Output = Row>,
    FeedForward: for<'r> Module<&'r Row, Output = OutRow>,
    Reshape<m![Hidden]>: Module<OutRow, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let row = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let output = self.feedforward.forward(&mut *device, &row);
        Reshape::<m![Hidden]>::default().forward(device, output)
    }
}

/// The leading dense layers, then the routed ones.
#[derive(DeviceSend)]
pub struct Layers<Dense, Routed> {
    pub dense: Dense,
    pub routed: Routed,
}

/// The env and the state hold one part for the dense layers and one for the routed.
impl<'s, X, DenseEnv, RoutedEnv, DenseState, RoutedState, Dense, Routed>
    Module<(X, (DenseEnv, RoutedEnv), &'s mut (DenseState, RoutedState))> for Layers<Dense, Routed>
where
    Dense: Module<(X, DenseEnv, &'s mut DenseState), Output = X>,
    Routed: Module<(X, RoutedEnv, &'s mut RoutedState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (hidden, (dense_env, routed_env), (dense, routed)): (
            X,
            (DenseEnv, RoutedEnv),
            &'s mut (DenseState, RoutedState),
        ),
    ) -> X {
        let hidden = self.dense.forward(&mut *device, (hidden, dense_env, dense));
        self.routed.forward(device, (hidden, routed_env, routed))
    }
}

type Embedding = OffsetEmbedding<Hidden, embedding::Embedding<Vocabulary, Hidden>>;

type Projection = attention::LatentProjection<
    Query,
    KeyValue,
    RmsNorm<Latent>,
    rotary::Frequencies<Rotary>,
    rotary::Adjacent<Rotary>,
    latent::Key<Heads, Content, Value, Latent>,
>;

type Query = SplitQuery<
    Linear<Hidden, QueryWidth>,
    m![Heads,{Symbol<latent::Combined<Content,Rotary>>}],
    Content,
    Rotary,
>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type KeyValue =
    SplitKeyValue<Hidden, Matrix<Hidden, latent::Combined<Latent, Rotary>>, Latent, Rotary>;

type Matrix<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; 0]>;

type Attend = latent::Attention<Heads, Latent, Rotary, Tokens>;

type Output =
    LatentOutput<latent::Value<Heads, Content, Value, Latent>, Linear<OutputWidth, Hidden>>;

pub type Attention = attention::Latent<Projection, latent::Scatter, Attend, Output>;

type Mlp<I> =
    RowMlp<Hidden, Glu<Matrix<Hidden, I>, Silu, Matrix<Hidden, I>, Multiply, Matrix<I, Hidden>>>;

type Router = TopKRouter<Hidden, Matrix<Hidden, ExpertCount>, TopK<ExpertCount, Selected>>;

type ExpertMlp = feedforward::ExpertMlp<
    Experts<Hidden, ExpertWidth, 64>,
    Silu,
    Experts<Hidden, ExpertWidth, 64>,
    Multiply,
    Experts<ExpertWidth, Hidden, 64>,
>;

type Norm = RmsNorm<Hidden>;

pub const LAYERS: usize = 27;

/// The leading layers whose feed-forward is dense: `first_k_dense_replace`.
pub const DENSE_LAYERS: usize = 1;

pub type Hidden = geometry::Hidden<2048>;
pub type DenseWidth = swiglu::Intermediate<10944>;
pub type SharedWidth = swiglu::Intermediate<2816>;
pub type ExpertWidth = swiglu::Intermediate<1408>;

axes![
    Heads = 16,
    Latent = 512,
    Rotary = 64,
    Content = 128,
    Value = 128
];

#[derive(Clone, Debug)]
pub struct QueryWidth;

impl AxisName for QueryWidth {
    const NAME: Ident = Ident::new("QueryWidth");
    const SIZE: usize = Heads::SIZE * (Content::SIZE + Rotary::SIZE);
}

#[derive(Clone, Debug)]
pub struct OutputWidth;

impl AxisName for OutputWidth {
    const NAME: Ident = Ident::new("OutputWidth");
    const SIZE: usize = Heads::SIZE * Value::SIZE;
}

axes![
    Vocabulary = 102400,
    Tokens = 163840,
    ExpertCount = 64,
    Selected = 6
];

/// A published DeepSeek-V2 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// A head's features are its value's (`v_head_dim`), so its heads' together are the output
/// projection's input; its queries and keys add the rotated features.
impl Geometry for Size<"Lite"> {
    const SIZE: &'static str = "Lite";
    const MODEL_TYPE: &'static str = "deepseek_v2";
    type Queries = OutputWidth;
    type Hidden = Hidden;
    type Intermediate = DenseWidth;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = QueryGroups<1>;
    type Head = Value;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, Space: Memory> = RmsNorm<
        W,
        EPSILON,
        m![1],
        Weight<m![W], m![1], <Space as Memory>::Tensor<bf16, m![1], m![W]>>,
    >;

    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

type LatentLayer<Projection, Write, Attend, Project, FeedForward, Norm, Add> = transformer::PreNorm<
    attention::Latent<Projection, Write, Attend, Project>,
    FeedForward,
    Norm,
    Add,
>;

/// Source: vLLM `vllm/model_executor/models/AXK1.py`.
/// The leading `first_k_dense_replace` layers' feed-forward is dense, that of every later layer
/// routed: `moe_layer_freq` is one.
pub type AXK1ForCausalLM<
    Embedding,
    Projection,
    Write,
    Attend,
    Project,
    Mlp,
    Router,
    Experts,
    Weighting,
    SharedMlp,
    Add,
    Norm,
    Head,
    const DENSE_LAYERS: usize,
    const ROUTED_LAYERS: usize,
> = language::CausalLm<
    Embedding,
    Layers<
        [LatentLayer<Projection, Write, Attend, Project, Mlp, Norm, Add>; DENSE_LAYERS],
        [LatentLayer<
            Projection,
            Write,
            Attend,
            Project,
            feedforward::Moe<feedforward::Routed<Router, Experts, Weighting>, SharedMlp, Add>,
            Norm,
            Add,
        >; ROUTED_LAYERS],
    >,
    Norm,
    Head,
>;
