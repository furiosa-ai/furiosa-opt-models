//! Qwen3 MoE, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature Qwen3 MoE does not serve.
//!
//! - Every layer is sparse: a size's `Intermediate` is its experts' width, and every size routes
//!   each row to 8 of 128 SwiGLU experts, the row's top eight router probabilities renormalized.
//! - Every size normalizes its queries and keys head by head, over 128-feature heads.
//! - [`Model`] and [`Body`] are the catalog's composition, over the [`Qwen3Moe`] template.

pub use super::Head;
use super::mixtral::{
    Attend, Common, DbrxForCausalLM, ExpertMlp, HeadProjection, Linear, Qkv, Router, WeightNorm,
};
use super::{Config, Geometry};
use crate::models::{
    Family,
    config::{self, Constant, Disabled},
};
use crate::modules::{attention, feedforward::moe::Reduce};
pub use crate::ops::linear::grouped_moe::{MoeGroupMap, exchange_transfer};
use crate::ops::{
    attention::geometry,
    embedding::Embedding,
    index::scatter::Scatter,
    linear::grouped_moe::{self, GroupedMoe},
    normalization::RmsNorm,
    pointwise::add::Add,
    rotary::Rotary,
    swiglu,
};
use crate::schedule::algebra::Context;
pub use crate::schedule::decoder::moe::MoeDecoderBlock as Block;
use crate::tensor::memory::Memory;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData};

pub type Model<
    H = Hidden,
    I = Intermediate,
    Q = Queries,
    K = Heads,
    V = Vocabulary,
    const N: usize = LAYERS,
    const E: usize = EXPERTS,
    const S: usize = 8,
> = Qwen3Moe<
    Embedding<V, H>,
    Qkv<H, QueryWidth<Q>, KvWidth<K>, Q, K>,
    RmsNorm<Head>,
    RmsNorm<Head>,
    Rotary<Head>,
    Scatter,
    (),
    Attend<K, Groups<Q, K>>,
    Linear<QueryWidth<Q>, H>,
    Router<H, ExpertCount<E>, Selected<S>>,
    ExpertMlp<H, I, E>,
    Reduce,
    RmsNorm<H>,
    Add,
    HeadProjection<H, V>,
    N,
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
> = Model<H, I, Q, K, V, N, E, S>::Body;

/// Bucket-free grouped MoE combinator bound to Qwen3 MoE's `E` experts and top-`S` routing.
pub type GroupedMlp<R, M, const E: usize = EXPERTS, const S: usize = 8> = GroupedMoe<E, S, R, M>;

/// Source: vLLM `vllm/model_executor/models/qwen3_moe.py`.
pub type Qwen3Moe<
    Embedding,
    Qkv,
    QueryNorm,
    KeyNorm,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Router,
    Experts,
    Weighting,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = DbrxForCausalLM<
    Embedding,
    attention::NormalizedQkv<Qkv, QueryNorm, KeyNorm>,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Router,
    Experts,
    Weighting,
    Norm,
    Add,
    Head,
    DEPTH,
>;

pub const LAYERS: usize = 48;
pub const EXPERTS: usize = 128;

pub type Hidden = geometry::Hidden<2048>;
pub type Intermediate = swiglu::Intermediate<768>;
pub type Vocabulary = geometry::Vocabulary<151936>;

const EPSILON: usize = 1e-6_f32.to_bits() as usize;

#[derive(Clone, Debug)]
pub struct Heads<const N: usize = 4>;
impl<const N: usize> AxisName for Heads<N> {
    const NAME: Ident = Ident::new("KvHeads");
    const SIZE: usize = N;
}

#[derive(Clone, Debug)]
pub struct Queries<const N: usize = 32>;
impl<const N: usize> AxisName for Queries<N> {
    const NAME: Ident = Ident::new("Queries");
    const SIZE: usize = N;
}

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

#[derive(Clone, Debug)]
pub struct Groups<Q = Queries, K = Heads>(PhantomData<(Q, K)>);
impl<Q: AxisName, K: AxisName> AxisName for Groups<Q, K> {
    const NAME: Ident = Ident::new("QueryGroups");
    const SIZE: usize = {
        assert!(K::SIZE > 0 && Q::SIZE.is_multiple_of(K::SIZE));
        Q::SIZE / K::SIZE
    };
}

/// A published Qwen3 MoE checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"30B-A3B"> {
    const SIZE: &'static str = "30B-A3B";
    const FAMILY: &'static str = "qwen3_moe";
    type Queries = QueryWidth<Queries<32>>;
    type Hidden = geometry::Hidden<2048>;
    type Intermediate = swiglu::Intermediate<768>;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = Groups<Queries<32>, Heads>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = WeightNorm<W, X, EPSILON>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

impl Geometry for Size<"235B-A22B"> {
    const SIZE: &'static str = "235B-A22B";
    const FAMILY: &'static str = "qwen3_moe";
    type Queries = QueryWidth<Queries<64>>;
    type Hidden = geometry::Hidden<4096>;
    type Intermediate = swiglu::Intermediate<1536>;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = Groups<Queries<64>, Heads>;
    type Head = Head;
    type Layers<L> = [L; Self::LAYERS];
    type Norm<W: AxisName, X: Memory> = WeightNorm<W, X, EPSILON>;
    const LAYERS: usize = 94;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Family-specific fields of a Qwen3 MoE checkpoint.
#[derive(Deserialize)]
#[serde(bound = "G: Geometry")]
pub struct Extra<G: Geometry> {
    moe_intermediate_size: config::Size<G::Intermediate>,
    num_experts: config::Size<ExpertCount<EXPERTS>>,
    num_experts_per_tok: config::Size<Selected<8>>,
    #[serde(default)]
    norm_topk_prob: bool,
    #[serde(default)]
    mlp_only_layers: Vec<usize>,
    #[serde(default)]
    decoder_sparse_step: Constant<1>,
    #[serde(default)]
    use_sliding_window: Disabled,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(flatten, deserialize_with = "config::flattened")]
    common: Common,
}

impl<const N: &'static str> TryFrom<Config<Self, Extra<Self>>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Config<Self, Extra<Self>>) -> io::Result<Self> {
        hf.check_core()?;
        let Extra {
            moe_intermediate_size: config::Size { .. },
            num_experts: config::Size { .. },
            num_experts_per_tok: config::Size { .. },
            norm_topk_prob,
            mlp_only_layers,
            decoder_sparse_step: Constant,
            use_sliding_window: Disabled,
            attention_bias: Disabled,
            common,
        } = hf.extra;
        common.check()?;
        config::compiled("norm_topk_prob", norm_topk_prob, true)?;
        config::compiled("mlp_only_layers", mlp_only_layers.as_slice(), &[])?;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Config<Self, Extra<Self>>;
}

/// Execution context for Qwen3 MoE grouped execution.
pub const fn context() -> Context {
    grouped_moe::context()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schedule::algebra::{Transfer, fits_sram, is_legal_convert};

    axes![TestRows = 64];

    /// Qwen3-30B-A3B `MoeGroupMap` stays legal across chip counts and config refuses dense layers.
    #[test]
    fn config_accepts_30b_and_refuses_dense_layers() {
        type Single = MoeGroupMap<TestRows, Hidden, m![1]>;
        type Tp4 = MoeGroupMap<TestRows, Hidden, m![4]>;
        assert!(fits_sram::<bf16, Single>() && fits_sram::<bf16, Tp4>());
        assert_eq!(context(), Context::Main);
        assert!(is_legal_convert::<Single, Tp4>(exchange_transfer(4)));
        assert_eq!(exchange_transfer(1), Transfer::Noop);

        let mut doc = serde_json::json!({
            "hidden_size": 2048, "moe_intermediate_size": 768, "num_hidden_layers": 48,
            "num_attention_heads": 32, "num_key_value_heads": 4, "head_dim": 128,
            "vocab_size": 151936, "rms_norm_eps": 1e-6, "num_experts": 128,
            "num_experts_per_tok": 8, "max_position_embeddings": 40960, "hidden_act": "silu",
            "norm_topk_prob": true, "mlp_only_layers": [], "decoder_sparse_step": 1,
            "rope_theta": 1e6,
        });
        assert!(Size::<"30B-A3B">::parse(&doc).is_ok());
        doc["mlp_only_layers"] = serde_json::json!([0]);
        assert_eq!(
            Size::<"30B-A3B">::parse(&doc).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }
}
