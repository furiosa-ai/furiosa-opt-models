//! Qwen3, by published size: the [`Catalog`] binding over a [`Size`] and the [`Form`] of the
//! projections, whose roots a launch runs, e.g. `launch::Model<Size<"0.6B">, form::Affine>`.
//!
//! - A size's [`Geometry`] is what its checkpoints declare; its [`Decode`] is how a call of it is
//!   compiled today, the context it serves included.
//! - [`Catalog`] is the one binding of `Qwen3ForCausalLM` every projection form instantiates: a
//!   [`Form`] chooses only the six projection weights, BF16 dense matrices, channel-scaled E4M3 or
//!   block-scaled E4M3.
//! - A size's [`Front`] is whether its family normalizes each query and key head; Llama's sizes
//!   instantiate the catalog without the head norms.
//! - Every size has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use std::fmt;
use std::marker::PhantomData;

use super::{Geometry, LlamaEmbeddingModel, Qwen2ForCausalLM};
use crate::Named;
use crate::models::decoder::attention::{Chunks, Head, KvHeads, PaddedVocabulary, Windows};
use crate::models::decoder::{Form, SliceForm, launch};
use crate::modules::attention::{self, NormalizedQkv};
use crate::modules::language::{self, Greedy};
use crate::modules::transformer;
use crate::ops::functional::attention::full::{self, head::Replicated, paged};
use crate::ops::functional::attention::geometry::{self, QueryGroups, QueryWidth, scale};
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::index::gather::Gather;
use crate::ops::functional::index::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::{RmsNorm, span::Tiled};
use crate::ops::functional::pointwise::add::Add;
use crate::ops::functional::reduction::Argmax;
use crate::ops::functional::rotary::Rotary;
use crate::ops::functional::swiglu;
use crate::specialize::attention::Decode;
use crate::tensor::axis::{self, Limit};
use crate::tensor::form::Weight;
use crate::tensor::memory::{Hbm, Layered, Memory, StackedMemory};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use catalog::Depth;
use furiosa_opt_std::prelude::*;

pub mod dense;
pub mod fp8;

/// A published Qwen3 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<S, X> = Greedy<
    Hidden<S>,
    Vocabulary<S>,
    Affine<
        <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
        <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Vocabulary<S>> }]>,
    >,
    Argmax<Vocabulary<S>, Chip, <X as Memory>::Tensor<i32, Chip, m![{ Symbol<Vocabulary<S>> }]>>,
>;

type Hidden<S> = <S as Geometry>::Hidden;
type Vocabulary<S> = <S as Geometry>::Vocabulary;
type Groups<S> = <S as Geometry>::Groups;
type Norm<S, W, X> = <S as Geometry>::Norm<W, X>;

/// Whether a family normalizes each query and key head of a row: Qwen3 does by `Norm`, Llama
/// takes the heads as projected.
pub trait Front {
    /// The norm of each query or key head of the catalog's layer: `Norm`, or none, `()`.
    type HeadNorm<Norm>;

    fn slice_head_norm<T, U>(
        norm: &Self::HeadNorm<T>,
        f: impl FnOnce(&T) -> U,
    ) -> Self::HeadNorm<U>;
}

impl<const N: &'static str> Front for Size<N> {
    type HeadNorm<Norm> = Norm;

    fn slice_head_norm<T, U>(norm: &T, f: impl FnOnce(&T) -> U) -> U {
        f(norm)
    }
}

type Intermediate<S> = <S as Geometry>::Intermediate;

/// The score multiplier of Qwen3's 128-feature heads.
const SCALE: usize = scale(Head::SIZE);

/// The norm of every Qwen3 size: `rms_norm_eps` 1e-6.
type QwenNorm<W, X> =
    RmsNorm<W, { EPSILON }, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

const EPSILON: usize = 1e-6_f32.to_bits() as usize;

impl Geometry for Size<"0.6B"> {
    const SIZE: &'static str = "0.6B";
    const MODEL_TYPE: &'static str = "qwen3";
    type Queries = QueryWidth<2048>;
    type Hidden = geometry::Hidden<1024>;
    type Intermediate = swiglu::Intermediate<3072>;
    type Vocabulary = PaddedVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<2>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = QwenNorm<W, X>;

    const LAYERS: usize = 28;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"1.7B"> {
    const SIZE: &'static str = "1.7B";
    const MODEL_TYPE: &'static str = "qwen3";
    type Queries = QueryWidth<2048>;
    type Hidden = geometry::Hidden<2048>;
    type Intermediate = swiglu::Intermediate<6144>;
    type Vocabulary = PaddedVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<2>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = QwenNorm<W, X>;

    const LAYERS: usize = 28;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"4B"> {
    const SIZE: &'static str = "4B";
    const MODEL_TYPE: &'static str = "qwen3";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<2560>;
    type Intermediate = swiglu::Intermediate<9728>;
    type Vocabulary = PaddedVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = QwenNorm<W, X>;

    const LAYERS: usize = 36;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = true;
}

impl Geometry for Size<"8B"> {
    const SIZE: &'static str = "8B";
    const MODEL_TYPE: &'static str = "qwen3";
    type Queries = QueryWidth<4096>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<12288>;
    type Vocabulary = PaddedVocabulary;
    type KvHeads = KvHeads;
    type Groups = QueryGroups<4>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = QwenNorm<W, X>;

    const LAYERS: usize = 36;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

// The rotary tiles of a launch's 1024 rows.
axes![Slots = 8];

impl Decode for Size<"0.6B"> {
    type Rows = Limit<16, 64>;
    type Windows = Windows<256>;
    type Capacity = axis::Rows<1024>;
    type Reach = axis::Rows<2048>;
    type Sequences = axis::Rows<8>;
    type Slots = Slots;
}

impl Tiled for geometry::Hidden<1024> {
    type Capacity = axis::Rows<126>;
    type Last = axis::Rows<4>;
}

impl Decode for Size<"1.7B"> {
    type Rows = Limit<16, 64>;
    type Windows = Windows<256>;
    type Capacity = axis::Rows<1024>;
    type Reach = axis::Rows<2048>;
    type Sequences = axis::Rows<8>;
    type Slots = Slots;
}

impl Tiled for geometry::Hidden<2048> {
    type Capacity = axis::Rows<126>;
    type Last = axis::Rows<4>;
}

impl Decode for Size<"4B"> {
    type Rows = Limit<16, 64>;
    type Windows = Windows<256>;
    type Capacity = axis::Rows<1024>;
    type Reach = axis::Rows<2048>;
    type Sequences = axis::Rows<8>;
    type Slots = Slots;
}

impl Tiled for geometry::Hidden<2560> {
    type Capacity = axis::Rows<126>;
    type Last = axis::Rows<4>;
}

impl Decode for Size<"8B"> {
    type Rows = Limit<64, 64>;
    // The shared context its checkpoint declares, by choice: its call's 192 tiles would hold 96
    // windows a row, and more windows take more tiles, a kernel change to measure.
    type Windows = Chunks;
    type Capacity = axis::Rows<1024>;
    type Reach = axis::Rows<2048>;
    type Sequences = axis::Rows<8>;
    type Slots = Slots;
}

impl Tiled for geometry::Hidden<4096> {
    type Capacity = axis::Rows<126>;
    type Last = axis::Rows<4>;
}

/// Source: vLLM `vllm/model_executor/models/qwen3.py`.
pub type Qwen3ForCausalLM<
    Embedding,
    Qkv,
    QueryNorm,
    KeyNorm,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = Qwen2ForCausalLM<
    Embedding,
    attention::NormalizedQkv<Qkv, QueryNorm, KeyNorm>,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    DEPTH,
>;

/// Source: SGLang `python/sglang/srt/models/qwen3_rm.py`.
pub type Qwen3ForRewardModel<
    Embedding,
    Qkv,
    QueryNorm,
    KeyNorm,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    const DEPTH: usize,
> = super::GPT2ForSequenceClassification<
    Embedding,
    attention::NormalizedQkv<Qkv, QueryNorm, KeyNorm>,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    Score,
    DEPTH,
>;

/// Source: SGLang `python/sglang/srt/models/qwen3_embedding.py`.
pub type Qwen3Model<
    Embedding,
    Qkv,
    QueryNorm,
    KeyNorm,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    const DEPTH: usize,
> = LlamaEmbeddingModel<
    Embedding,
    attention::NormalizedQkv<Qkv, QueryNorm, KeyNorm>,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Pool,
    DEPTH,
>;

/// What the one catalog binding is generic over, private to Qwen3.
mod catalog {
    /// The catalog binding and body of `ModelSize` in `Projection` form, with `Element` rotary
    /// values over `Mem`, at the layer count the size's layer array holds.
    pub trait Depth<ModelSize, Projection, Element, Mem> {
        type Catalog;
        type Body;
    }
}

/// The query heads of a size `S`: `num_attention_heads`, its key and value heads' groups.
pub struct QueryHeads<S>(PhantomData<fn() -> S>);

impl<S> Clone for QueryHeads<S> {
    fn clone(&self) -> Self {
        Self(PhantomData)
    }
}

impl<S> fmt::Debug for QueryHeads<S> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("QueryHeads")
    }
}

impl<S: Geometry + 'static> AxisName for QueryHeads<S> {
    const NAME: Ident = Ident::new("QueryHeads");
    const SIZE: usize = S::KvHeads::SIZE * S::Groups::SIZE;
}

type HeadOf<S> = <S as Geometry>::Head;
type KvHeadsOf<S> = <S as Geometry>::KvHeads;

/// The norm of each query and key head, its gain replicated over the slices.
type HeadNorm<S, X> = full::HeadNorm<
    <S as Geometry>::Head,
    Chip,
    Weight<
        Replicated<<S as Geometry>::Head>,
        Chip,
        <X as Memory>::Tensor<bf16, Chip, Replicated<<S as Geometry>::Head>>,
    >,
    F32<EPSILON>,
>;

type Embed<S, X> = Named<
    "embed_tokens",
    Embedding<
        Vocabulary<S>,
        Hidden<S>,
        Chip,
        Weight<
            m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }],
            Chip,
            <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
        >,
    >,
>;

/// The norms of a catalog layer's query and key heads, as the size's front takes them.
pub(crate) type QueryNorm<S, X> = <S as Front>::HeadNorm<Named<"q_norm", HeadNorm<S, X>>>;
pub(crate) type KeyNorm<S, X> = <S as Front>::HeadNorm<Named<"k_norm", HeadNorm<S, X>>>;

/// A catalog layer's query, key and value projections in form `P` and its head norms.
type Heads<S, P, X> = NormalizedQkv<Qkv<S, P, X>, QueryNorm<S, X>, KeyNorm<S, X>>;

type Qkv<S, P, X> = attention::Projection<
    Named<"q_proj", <P as Form>::Query<Hidden<S>, QueryHeads<S>, HeadOf<S>, X>>,
    Named<"k_proj", <P as Form>::Key<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X>>,
    Named<"v_proj", <P as Form>::Value<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X>>,
>;

type Attend<S> = full::Attention<
    PhantomData<(<S as Geometry>::KvHeads, Groups<S>, <S as Geometry>::Head)>,
    F32<SCALE>,
>;

type Ffn<S, P, X> = swiglu::Mlp<
    Hidden<S>,
    Intermediate<S>,
    <P as Form>::GateUp<Hidden<S>, Intermediate<S>, X>,
    <P as Form>::Down<Hidden<S>, Intermediate<S>, X>,
>;

/// One layer of the catalog binding, `model.layers.N`: a subtree that loads alone.
pub type Layer<S, P, C, X> = super::Qwen2Layer<
    Heads<S, P, X>,
    Rotary<HeadOf<S>, HeadOf<S>, C>,
    Scatter,
    Gather,
    Attend<S>,
    Named<"o_proj", <P as Form>::Output<<S as Geometry>::Queries, Hidden<S>, X>>,
    Ffn<S, P, X>,
    Norm<S, Hidden<S>, X>,
    Add,
>;

/// The family's causal model of `N` layers over `ModelSize`'s axes and `Projection`'s weights:
/// `Qwen3ForCausalLM`, or `LlamaForCausalLM` as Qwen2's.
type Bound<ModelSize, Projection, Element, Mem, const N: usize> = language::Decoder<
    Embed<ModelSize, Mem>,
    Layer<ModelSize, Projection, Element, Layered<N, Mem>>,
    Norm<ModelSize, Hidden<ModelSize>, Mem>,
    LmHead<ModelSize, Mem>,
>;

impl<
    ModelSize: Geometry + Front + 'static,
    Projection: Form,
    Element: Scalar,
    Mem: Memory,
    const N: usize,
> Depth<ModelSize, Projection, Element, Mem> for [(); N]
where
    swiglu::Down<Intermediate<ModelSize>>: AxisName,
{
    type Catalog = Bound<ModelSize, Projection, Element, Mem, N>;
    type Body = Bound<ModelSize, Projection, Element, Mem, N>::Body;
}

/// The catalog binding of `ModelSize` in `Projection` form, with `Element` rotary values over
/// memory `Mem`.
pub type Catalog<ModelSize, Projection, Element, Mem> =
    <<ModelSize as Geometry>::Layers<()> as Depth<ModelSize, Projection, Element, Mem>>::Catalog;

/// The catalog's body: the embedding, the layers and the final norm.
pub type CatalogBody<ModelSize, Projection, Element, Mem> =
    <<ModelSize as Geometry>::Layers<()> as Depth<ModelSize, Projection, Element, Mem>>::Body;

pub(crate) fn layer<S, P, C, X, H, const E: usize, const N: usize>(
    stack: &Layer<S, P, C, Layered<N, X>>,
    index: usize,
) -> Layer<S, P, C, Hbm>
where
    S: Geometry<
            Hidden = H,
            Norm<H, Layered<N, X>> = RmsNorm<
                H,
                E,
                Chip,
                Weight<m![H], Chip, <Layered<N, X> as Memory>::Tensor<bf16, Chip, m![H]>>,
            >,
            Norm<H, Hbm> = RmsNorm<H, E, Chip>,
        > + Front
        + 'static,
    H: AxisName,
    P: SliceForm,
    C: Scalar,
    X: StackedMemory,
    swiglu::Down<Intermediate<S>>: AxisName,
{
    let slice_norm = |norm: &S::Norm<H, Layered<N, X>>| {
        RmsNorm::new(Weight::new(X::slice(&norm.weight.tensor, index)))
    };
    let slice_head = |norm: &HeadNorm<S, Layered<N, X>>| full::HeadNorm {
        weight: Weight::new(X::slice(&norm.weight.tensor, index)),
        epsilon: norm.epsilon,
        head: PhantomData,
    };
    let attn = &stack.self_attn;
    let qkv = &attn.qkv.projection;
    let projection = attention::Projection {
        query: Named(P::query::<Hidden<S>, QueryHeads<S>, HeadOf<S>, X, N>(
            &qkv.projection.query.0,
            index,
        )),
        key: Named(P::key::<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X, N>(
            &qkv.projection.key.0,
            index,
        )),
        value: Named(P::value::<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X, N>(
            &qkv.projection.value.0,
            index,
        )),
    };
    let qkv = NormalizedQkv {
        projection,
        query_norm: S::slice_head_norm(&qkv.query_norm, |n| Named(slice_head(&n.0))),
        key_norm: S::slice_head_norm(&qkv.key_norm, |n| Named(slice_head(&n.0))),
    };
    let self_attn = attention::Attention {
        qkv: attention::Positioned {
            projection: qkv,
            positions: Rotary::new(),
        },
        cache: attention::KeyValue {
            write: Scatter,
            read: Gather,
        },
        attend: full::Attention::default(),
        output: Named(P::output::<S::Queries, Hidden<S>, X, N>(
            &attn.output.0,
            index,
        )),
    };
    let mlp = swiglu::Mlp::new(
        P::gate_up::<Hidden<S>, Intermediate<S>, X, N>(&stack.mlp.gate_up, index),
        P::down::<Hidden<S>, Intermediate<S>, X, N>(&stack.mlp.down, index),
    );
    transformer::PreNorm {
        input_layernorm: slice_norm(&stack.input_layernorm),
        self_attn,
        attention_add: Add,
        post_attention_layernorm: slice_norm(&stack.post_attention_layernorm),
        mlp,
        mlp_add: Add,
    }
}

/// The wide tiles of the size `S`'s work: as many as a call of its rows takes when every row
/// attends the whole context `S` is compiled for, so its call's work holds whatever it admits.
pub(crate) const fn tiles<S: Geometry + Decode + 'static>() -> usize {
    paged::Plan::waves::<S::Groups>(S::Rows::SIZE, launch::Positions::<S>::SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::functional::index::table::FIELDS;

    /// A call of a size's rows, each attending its whole compiled context, plans within the tiles
    /// the size's launch work is compiled for, under either tiling.
    #[test]
    fn plans_every_row_over_the_whole_context() {
        fn rows<S: Decode>(keys: usize) -> Vec<[i32; FIELDS]> {
            let row = |at: usize| [at, 1, keys - 1, 0, keys.div_ceil(16)].map(|f| f as i32);
            (0..S::Rows::SIZE).map(row).collect()
        }
        fn context<S: Decode + 'static>() -> usize {
            launch::Positions::<S>::SIZE
        }
        let ids = vec![1; 1 << 18];
        type Rows<S> = <S as Decode>::Rows;
        let small = rows::<Size<"0.6B">>(context::<Size<"0.6B">>());
        let grouped = rows::<Size<"4B">>(context::<Size<"4B">>());
        let large = rows::<Size<"8B">>(context::<Size<"8B">>());
        for tiling in [paged::Tiling::Adaptive, paged::Tiling::Fixed] {
            launch::Work::<Size<"0.6B">>::sequential::<Rows<Size<"0.6B">>>(&small, &ids, tiling)
                .unwrap();
            launch::Work::<Size<"4B">>::sequential::<Rows<Size<"4B">>>(&grouped, &ids, tiling)
                .unwrap();
            launch::Work::<Size<"8B">>::sequential::<Rows<Size<"8B">>>(&large, &ids, tiling)
                .unwrap();
        }
    }
}
