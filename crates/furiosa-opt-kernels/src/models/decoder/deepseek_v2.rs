//! DeepSeek-V2: a decoder of latent attention and routed experts.
//!
//! - Attention is latent: keys and values are read from one compressed row a token ([`Latent`])
//!   and a shared rotated key ([`Rotary`]).
//! - The first layer's feed-forward is dense; every later one routes each row to 6 of 64 SwiGLU
//!   experts, weighed by their router probabilities as they are, beside two shared experts.

use crate::Module;
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::shape;
use crate::models::decoder::mixtral::TopKRouter;
use crate::modules::activation::Silu;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::experts::Experts;
use crate::modules::feedforward::moe::TopK;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary as RotaryLayer;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, feedforward, language};
use crate::tensor::{
    Chip, layout::Single, memory::Transfer, prelude::Device, prelude::DeviceSend, prelude::*,
};
use std::marker::PhantomData;

pub type DeepseekV2ForCausalLM = language::Decoder<
    Embedding,
    Layers<
        [PreNorm<Attention, Mlp<DenseWidth>, Norm, Add>; DENSE_LAYERS],
        [PreNorm<Attention, Moe<ExpertMlp, Mlp<SharedWidth>, Add>, Norm, Add>;
            LAYERS - DENSE_LAYERS],
    >,
    Norm,
    Linear<Hidden, Vocabulary>,
>;

pub type Body = DeepseekV2ForCausalLM::Body;

pub type Head = DeepseekV2ForCausalLM::Head;

/// Projects the queries and the shared key/value latent, rotating only their rotary channels.
#[derive(DeviceSend)]
pub struct LatentProjection<Query, KeyValue, Norm, Phases, Rotate, Absorb> {
    pub query: Query,
    pub key_value: KeyValue,
    pub norm: Norm,
    pub phases: Phases,
    pub rotate: Rotate,
    pub absorb: Absorb,
}

impl<
    X,
    P,
    Q,
    RotaryQuery,
    L,
    RotaryKey,
    NormalizedLatent,
    F,
    RotatedQuery,
    RotatedKey,
    AbsorbedQuery,
    Query,
    KeyValue,
    Norm,
    Phases,
    Rotate,
    Absorb,
> Module<(&X, &P)> for LatentProjection<Query, KeyValue, Norm, Phases, Rotate, Absorb>
where
    Query: for<'x> Module<&'x X, Output = (Q, RotaryQuery)>,
    KeyValue: for<'x> Module<&'x X, Output = (L, RotaryKey)>,
    Norm: for<'x> Module<&'x L, Output = NormalizedLatent>,
    Phases: for<'x> Module<&'x P, Output = F>,
    Rotate: for<'a> Module<(&'a RotaryQuery, &'a RotaryKey, &'a F), Output = (RotatedQuery, RotatedKey)>,
    Absorb: for<'x> Module<&'x Q, Output = AbsorbedQuery>,
{
    type Output = ((AbsorbedQuery, RotatedQuery), NormalizedLatent, RotatedKey);

    fn forward(&self, device: &mut Device, (input, positions): (&X, &P)) -> Self::Output {
        let (query, query_rotary) = self.query.forward(&mut *device, input);
        let (latent, key_rotary) = self.key_value.forward(&mut *device, input);
        let latent = self.norm.forward(&mut *device, &latent);
        let phases = self.phases.forward(&mut *device, positions);
        let (query_rotary, key_rotary) = self
            .rotate
            .forward(&mut *device, (&query_rotary, &key_rotary, &phases));
        let query = self.absorb.forward(device, &query);
        ((query, query_rotary), latent, key_rotary)
    }
}

#[derive(DeviceSend)]
pub struct SplitQuery<Projection, View, Content, Rotary> {
    pub projection: Projection,
    pub axes: PhantomData<(View, Content, Rotary)>,
}

impl<
    D: Scalar,
    Chips: M,
    Input: Cells,
    Rows: AxisName,
    Width: AxisName,
    I,
    Projection,
    Content: AxisName,
    Rotary: AxisName,
> Module<I> for SplitQuery<Projection, m![Rows, Width], Content, Rotary>
where
    Projection: Module<I, Output = HbmTensor<D, Chips, Input>>,
{
    type Output = (
        HbmTensor<D, Chips, m![Rows, Content]>,
        HbmTensor<D, Chips, m![Rows, Rotary]>,
    );

    fn forward(&self, device: &mut Device, input: I) -> Self::Output {
        const { assert!(Width::SIZE == Content::SIZE + Rotary::SIZE) };
        let projected = self.projection.forward(&mut *device, input);
        let _viewed: HbmTensor<D, Chips, m![Rows, Width]> = shape::reshape(device, projected);
        todo!("NPU split of each row into its first L and remaining R feature columns")
    }
}

#[derive(DeviceSend)]
pub struct SplitKeyValue<Hidden, Matrix, Latent, Rotary> {
    pub matrix: Matrix,
    pub axes: PhantomData<(Hidden, Latent, Rotary)>,
}

impl<
    D: MaterializableScalar,
    OutD: Scalar,
    Chips: M,
    Input: Cells,
    Rows: AxisName,
    Width: AxisName,
    Hidden: AxisName,
    Matrix,
    Latent: AxisName,
    Rotary: AxisName,
> Module<&HbmTensor<D, Chips, Input>> for SplitKeyValue<Hidden, Matrix, Latent, Rotary>
where
    Matrix: for<'r> Module<
            &'r HbmTensor<D, Chips, m![Single, Hidden]>,
            Output = HbmTensor<OutD, Chips, m![Rows, Width]>,
        >,
{
    type Output = (
        HbmTensor<OutD, Chips, m![Rows, Latent]>,
        HbmTensor<OutD, Chips, m![Rows, Rotary]>,
    );

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, Input>) -> Self::Output {
        const { assert!(Width::SIZE == Latent::SIZE + Rotary::SIZE) };
        let row: HbmTensor<D, Chips, m![Single, Hidden]> = shape::reshape(&mut *device, input);
        let _combined = self.matrix.forward(device, &row);
        todo!("NPU split of each row into its first L and remaining R feature columns")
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

impl<
    D: MaterializableScalar,
    OutD: Scalar,
    Chips: M,
    Input: Cells,
    OutLayout: Cells,
    Hidden: AxisName,
    FeedForward,
> Module<&HbmTensor<D, Chips, Input>> for RowMlp<Hidden, FeedForward>
where
    FeedForward: for<'r> Module<
            &'r HbmTensor<D, Chips, m![Single, Hidden]>,
            Output = HbmTensor<OutD, Chips, OutLayout>,
        >,
{
    type Output = HbmTensor<OutD, Chips, m![Hidden]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, Input>) -> Self::Output {
        let row: HbmTensor<D, Chips, m![Single, Hidden]> = shape::reshape(&mut *device, input);
        let output = self.feedforward.forward(&mut *device, &row);
        shape::reshape(device, output)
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

type Embedding = language::Embedding<Vocabulary, Hidden>;

type Projection = LatentProjection<
    Query,
    KeyValue,
    RmsNorm<Latent>,
    RotaryLayer<
        Rotary,
        Rotary,
        bf16,
        Chip,
        (
            HbmTensor<f32, m![1], m![Rotary / 2]>,
            HbmTensor<f32, m![1], m![1]>,
        ),
    >,
    RotaryLayer<Rotary>,
    compressed::Key<Heads, Content, Value, Latent>,
>;

type Query = SplitQuery<
    Linear<Hidden, QueryWidth>,
    m![Heads,{Symbol<compressed::Combined<Content,Rotary>>}],
    Content,
    Rotary,
>;

type Linear<I, O> = linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type KeyValue =
    SplitKeyValue<Hidden, Matrix<Hidden, compressed::Combined<Latent, Rotary>>, Latent, Rotary>;

type Matrix<I, O> =
    linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; 0]>;

type Attend = compressed::Attention<Heads, Latent, Rotary, Tokens>;

type Output =
    LatentOutput<compressed::Value<Heads, Content, Value, Latent>, Linear<OutputWidth, Hidden>>;

/// Attention over a cache of key/value latents, one per token.
pub type Attention =
    attention::Attention<Projection, Attend, Output, "o_proj", (), compressed::Scatter>;

type Mlp<I> = RowMlp<
    Hidden,
    feedforward::Mlp<
        Matrix<Hidden, I>,
        Silu,
        Matrix<I, Hidden>,
        Matrix<Hidden, I>,
        Multiply,
        "up_proj",
        "down_proj",
    >,
>;

type Router = TopKRouter<Hidden, Matrix<Hidden, ExpertCount>, TopK<ExpertCount, Selected>>;

type ExpertMlp = feedforward::ExpertMlp<
    Experts<Hidden, ExpertWidth, 64>,
    Silu,
    Experts<Hidden, ExpertWidth, 64>,
    Multiply,
    Experts<ExpertWidth, Hidden, 64>,
    Router,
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

pub mod compressed {
    //! Latent attention, whose cache holds one latent vector and a rotary key per token: its
    //! operands, its up-projections, its cache write and its attention.

    use crate::Module;
    use crate::tensor::{cache::Block, layout::Single, prelude::*};
    use std::marker::PhantomData;

    /// Concatenated latent and rotary dimensions.
    #[derive(Clone, Debug)]
    pub struct Combined<L, R>(PhantomData<(L, R)>);

    impl<L: AxisName, R: AxisName> AxisName for Combined<L, R> {
        const NAME: Ident = Ident::new("Combined");
        const SIZE: usize = L::SIZE + R::SIZE;
    }

    /// Packed per-head nonrotary key and value projection width.
    #[derive(Clone, Debug)]
    pub struct ProjectionWidth<H, N, V>(PhantomData<(H, N, V)>);

    impl<H: AxisName, N: AxisName, V: AxisName> AxisName for ProjectionWidth<H, N, V> {
        const NAME: Ident = Ident::new("ProjectionWidth");
        const SIZE: usize = H::SIZE * (N::SIZE + V::SIZE);
    }

    pub type Rows<H, D> = HbmTensor<bf16, m![1], m![H, D]>;

    /// Latent and rotary query channels, with one row per query head.
    pub type Query<H, L, R> = (Rows<H, L>, Rows<H, R>);

    /// Logical token slot within blocked latent storage.
    pub type Slot = HbmTensor<i32, m![1], m![Single]>;

    /// The first L channels are both the latent key and value; the last R contain the rotary key.
    #[derive(DeviceSend)]
    pub struct LatentKeyValue<L: AxisName, R: AxisName> {
        pub blocks: Slice<HbmTensor<bf16, m![1], m![Block, { Symbol<Combined<L, R>> }]>>,
    }

    /// Additive attention bias per logical history token.
    pub type Bias = Slice<HbmTensor<f32, m![1], m![Single]>>;

    /// Block IDs of a history of at most `T` tokens.
    #[derive(Clone, Debug)]
    pub struct Table<T>(PhantomData<fn() -> T>);

    impl<T: AxisName> AxisName for Table<T> {
        const NAME: Ident = Ident::new("Table");
        const SIZE: usize = T::SIZE.div_ceil(Block::SIZE);
    }

    /// Block IDs, token count and optional additive mask for a latent attention history.
    #[derive(DeviceSend)]
    pub struct History<Blocks: AxisName, B = ()> {
        /// Physical block IDs in logical history order; those past the visible tokens are unread.
        pub blocks: HbmTensor<i32, m![1], m![Blocks]>,
        /// Number of logical tokens visible to attention.
        pub length: Slot,
        /// Per-token additive mask, or `()` for an unmasked history.
        pub bias: B,
    }

    /// Multiply each query's nonrotary channels by the corresponding key up-projection.
    #[derive(DeviceSend)]
    pub struct Key<H: AxisName, N: AxisName, V: AxisName, L: AxisName> {
        pub weight: HbmTensor<bf16, m![1], m![{ Symbol<ProjectionWidth<H, N, V>> }, L]>,
    }

    impl<H: AxisName, N: AxisName, V: AxisName, L: AxisName> Module<&Rows<H, N>> for Key<H, N, V, L> {
        type Output = Rows<H, L>;

        fn forward(&self, _: &mut Device, _: &Rows<H, N>) -> Self::Output {
            todo!("NPU output[h,l] = sum_n input[h,n] * weight[h*(N+V)+n,l], BF16 output")
        }
    }

    /// Use the value part of the same packed key/value up-projection after latent attention.
    #[derive(DeviceSend)]
    pub struct Value<H: AxisName, N: AxisName, V: AxisName, L: AxisName> {
        pub weight: HbmTensor<bf16, m![1], m![{ Symbol<ProjectionWidth<H, N, V>> }, L]>,
    }

    impl<H: AxisName, N: AxisName, V: AxisName, L: AxisName> Module<&Rows<H, L>> for Value<H, N, V, L> {
        type Output = Rows<H, V>;

        fn forward(&self, _: &mut Device, _: &Rows<H, L>) -> Self::Output {
            todo!("NPU output[h,v] = sum_l input[h,l] * weight[h*(N+V)+N+v,l], BF16 output")
        }
    }

    /// Store one latent vector followed by its rotary key, leaving other token slots unchanged.
    #[derive(Clone, Copy, DeviceSend)]
    pub struct Scatter;

    impl<L: AxisName, R: AxisName>
        Module<(
            &mut LatentKeyValue<L, R>,
            &Slot,
            (&Rows<Single, L>, &Rows<Single, R>),
        )> for Scatter
    {
        type Output = ();

        fn forward(
            &self,
            _: &mut Device,
            _: (
                &mut LatentKeyValue<L, R>,
                &Slot,
                (&Rows<Single, L>, &Rows<Single, R>),
            ),
        ) {
            todo!(
                "NPU write latent followed by rotary key into slot/Block, slot%Block; other rows unchanged"
            )
        }
    }

    /// Softmax of `scale * (q_latent · latent + q_rotary · rotary) + bias` reduces latent values.
    /// Only tokens below the history length participate; all-masked queries produce zero.
    #[derive(DeviceSend)]
    pub struct Attention<H, L, R, T> {
        /// Multiplier applied to both query/key dot products before additive bias.
        pub scale: HbmTensor<f32, m![1], m![1]>,
        /// Query heads, latent width, rotary width and maximum history length.
        pub shape: PhantomData<(H, L, R, T)>,
    }

    impl<H: AxisName, L: AxisName, R: AxisName, T: AxisName>
        Module<(
            &Query<H, L, R>,
            &LatentKeyValue<L, R>,
            &History<Table<T>, ()>,
        )> for Attention<H, L, R, T>
    {
        type Output = Rows<H, L>;

        fn forward(
            &self,
            _: &mut Device,
            _: (
                &Query<H, L, R>,
                &LatentKeyValue<L, R>,
                &History<Table<T>, ()>,
            ),
        ) -> Self::Output {
            todo!(
                "NPU latent attention: score = scale*(q_latent dot latent + q_rotary dot rotary). \
                 No additive bias, softmax over logical rows below length, then reduce latent values. \
                 All-masked rows produce zero; validate length <= T and block/slot bounds."
            )
        }
    }

    impl<H: AxisName, L: AxisName, R: AxisName, T: AxisName>
        Module<(
            &Query<H, L, R>,
            &LatentKeyValue<L, R>,
            &History<Table<T>, &Bias>,
        )> for Attention<H, L, R, T>
    {
        type Output = Rows<H, L>;

        fn forward(
            &self,
            _: &mut Device,
            _: (
                &Query<H, L, R>,
                &LatentKeyValue<L, R>,
                &History<Table<T>, &Bias>,
            ),
        ) -> Self::Output {
            todo!(
                "NPU latent attention: score = scale*(q_latent dot latent + q_rotary dot rotary). \
                 Add the supplied per-token bias, softmax over logical rows below length, then reduce latent values. \
                 All-masked rows produce zero; validate length <= T and block/slot bounds."
            )
        }
    }
}

/// Adds shared expert output to probability-weighted routed expert output; the shared experts read
/// under the name their family gives them.
#[derive(Clone, DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Moe<Routed, Shared, Add> {
    pub routed: Routed,
    pub shared: Shared,
    pub add: Add,
}

impl<'x, X, Y, Z, O, Routed, Shared, Add> Module<&'x X> for Moe<Routed, Shared, Add>
where
    Routed: Module<&'x X, Output = Y>,
    Shared: Module<&'x X, Output = Z>,
    Add: for<'y> Module<(&'y Y, &'y Z), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: &'x X) -> O {
        let routed = self.routed.forward(&mut *device, input);
        let shared = self.shared.forward(&mut *device, input);
        self.add.forward(device, (&routed, &shared))
    }
}
