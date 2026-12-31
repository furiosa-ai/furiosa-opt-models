//! Qwen3 MoE: a decoder whose feed-forward routes each row to experts.
//!
//! - Every layer is sparse: `Intermediate` is the experts' width, and each row goes to 8 of 128
//!   SwiGLU experts, its top eight router probabilities renormalized.
//! - Queries and keys are normalized head by head, over 128-feature heads.

use crate::functional::activation::swiglu;
use crate::functional::attention::{Strategy, geometry};
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::mixtral::{NormalizedRouter, RowHead};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::experts::Experts;
use crate::modules::feedforward::moe::{Reduce, TopK};
use crate::modules::indexing::Scatter;
use crate::modules::language::Embedding;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, feedforward, language};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub type Qwen3MoeForCausalLM<
    H = Hidden,
    I = Intermediate,
    Q = Queries,
    K = Heads,
    V = Vocabulary,
    const N: usize = LAYERS,
    const E: usize = EXPERTS,
    const S: usize = 8,
> = language::Decoder<
    Embedding<V, H>,
    [PreNorm<
        attention::Attention<
            attention::Positioned<
                attention::NormalizedQkv<
                    Qkv<H, Q, K>,
                    RmsNorm<Head, F32<EPSILON>>,
                    RmsNorm<Head, F32<EPSILON>>,
                >,
                Rotary<Head>,
            >,
            attention::KeyValue<Scatter, ()>,
            Attend<Q, K>,
            Linear<QueryWidth<Q>, H>,
        >,
        feedforward::Routed<Router<H, E, S>, ExpertMlp<H, I, E>, Reduce>,
        Norm<H>,
        Add,
    >; N],
    Norm<H>,
    HeadProjection<H, V>,
>;

pub type Body<
    H = Hidden,
    I = Intermediate,
    Q = Queries,
    K = Heads,
    V = Vocabulary,
    const N: usize = LAYERS,
    const E: usize = EXPERTS,
    const S: usize = 8,
> = Qwen3MoeForCausalLM<H, I, Q, K, V, N, E, S>::Body;

type Qkv<H, Q, K> = attention::Projection<
    Projection<H, QueryWidth<Q>, Q>,
    Projection<H, KvWidth<K>, K>,
    Projection<H, KvWidth<K>, K>,
>;

type Projection<H, Width, Count> = ProjectedHeads<Linear<H, Width>, m![Count, Head]>;

type Linear<I, O> = linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type Attend<Q, K> = DotProduct<
    PhantomData<(K, Groups<Q, K>, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;

type Router<H, const E: usize, const S: usize> =
    NormalizedRouter<H, Gate<H, E>, TopK<ExpertCount<E>, Selected<S>>>;

type Gate<H, const E: usize> = linear::Linear<
    HbmTensor<bf16, m![1], m![{Symbol<ExpertCount<E>>}, H]>,
    [HbmTensor<bf16, m![1], m![{Symbol<ExpertCount<E>>}]>; 0],
>;

type ExpertMlp<H, I, const E: usize> =
    feedforward::ExpertMlp<Experts<H, I, E>, Silu, Experts<H, I, E>, Multiply, Experts<I, H, E>>;

type Norm<H> = RmsNorm<H, F32<EPSILON>>;

type HeadProjection<H, V> = RowHead<H, V, HeadMatrix<H, V>>;

type HeadMatrix<H, V> =
    linear::Linear<HbmTensor<bf16, m![1], m![V, H]>, [HbmTensor<bf16, m![1], m![V]>; 0]>;

pub const LAYERS: usize = 48;
pub const EXPERTS: usize = 128;

pub type Hidden = geometry::Hidden<2048>;
pub type Intermediate = swiglu::Intermediate<768>;

#[derive(Clone, Debug)]
pub struct QueryWidth<Q = Queries>(PhantomData<Q>);

impl<Q: AxisName> AxisName for QueryWidth<Q> {
    const NAME: Ident = Ident::new("QueryWidth");
    const SIZE: usize = Q::SIZE * Head::SIZE;
}

#[derive(Clone, Debug)]
pub struct KvWidth<K = Heads>(PhantomData<K>);

impl<K: AxisName> AxisName for KvWidth<K> {
    const NAME: Ident = Ident::new("KvWidth");
    const SIZE: usize = K::SIZE * Head::SIZE;
}

axes![Head = 128];

#[derive(Clone, Debug)]
pub struct Heads<const N: usize = 4>;

impl<const N: usize> AxisName for Heads<N> {
    const NAME: Ident = Ident::new("KvHeads");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
pub struct Groups<Q = Queries, K = Heads>(PhantomData<(Q, K)>);

impl<Q: AxisName, K: AxisName> AxisName for Groups<Q, K> {
    const NAME: Ident = Ident::new("QueryGroups");

    const SIZE: usize = {
        assert!(K::SIZE > 0 && Q::SIZE.is_multiple_of(K::SIZE));
        Q::SIZE / K::SIZE
    };
}

#[derive(Clone, Debug)]
pub struct Queries<const N: usize = 32>;

impl<const N: usize> AxisName for Queries<N> {
    const NAME: Ident = Ident::new("Queries");
    const SIZE: usize = N;
}

pub type Vocabulary = crate::functional::attention::geometry::Vocabulary<151936>;

#[derive(Clone, Debug)]
pub struct ExpertCount<const N: usize = EXPERTS>;

impl<const N: usize> AxisName for ExpertCount<N> {
    const NAME: Ident = Ident::new("ExpertCount");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
pub struct Selected<const N: usize = 8>;

impl<const N: usize> AxisName for Selected<N> {
    const NAME: Ident = Ident::new("Selected");
    const SIZE: usize = N;
}

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-6_f32.to_bits() as usize;
