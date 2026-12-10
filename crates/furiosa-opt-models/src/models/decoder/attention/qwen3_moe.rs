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
use super::{Geometry, Hf};
use crate::models::{
    Family,
    config::{self, Constant, Disabled},
};
use crate::modules::{attention, feedforward::moe::Reduce};
pub use crate::ops::linear::grouped_moe::{exchange_transfer, mapping};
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
use crate::schedule::algebra::{Method, Quantization};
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

macro_rules! const_axis {
    ($($ty:ident = $def:tt => $name:literal;)*) => {$(
        #[derive(Clone, Debug)]
        pub struct $ty<const N: usize = $def>;
        impl<const N: usize> AxisName for $ty<N> {
            const NAME: Ident = Ident::new($name);
            const SIZE: usize = N;
        }
    )*};
}

const_axis! {
    Heads = 4 => "KvHeads";
    Queries = 32 => "Queries";
    ExpertCount = EXPERTS => "ExpertCount";
    Selected = 8 => "Selected";
}

macro_rules! head_width {
    ($($ty:ident<$p:ident = $def:ty> => $name:literal;)*) => {$(
        #[derive(Clone, Debug)]
        pub struct $ty<$p = $def>(PhantomData<$p>);
        impl<$p: AxisName> AxisName for $ty<$p> {
            const NAME: Ident = Ident::new($name);
            const SIZE: usize = $p::SIZE * Head::SIZE;
        }
    )*};
}

head_width! {
    QueryWidth<Q = Queries> => "QueryWidth";
    KvWidth<K = Heads> => "KvWidth";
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

macro_rules! size_geometry {
    ($($size:literal => ($q:literal, $h:literal, $i:literal, $l:expr);)*) => {$(
        impl Geometry for Size<$size> {
            const SIZE: &'static str = $size;
            const FAMILY: &'static str = "qwen3_moe";
            type Queries = QueryWidth<Queries<$q>>;
            type Hidden = geometry::Hidden<$h>;
            type Intermediate = swiglu::Intermediate<$i>;
            type Vocabulary = Vocabulary;
            type KvHeads = Heads;
            type Groups = Groups<Queries<$q>, Heads>;
            type Head = Head;
            type Layers<L> = [L; Self::LAYERS];
            type Norm<W: AxisName, X: Memory> = WeightNorm<W, X, EPSILON>;
            const LAYERS: usize = $l;
            const EPSILON: usize = EPSILON;
            const TIED_EMBEDDINGS: bool = false;
        }
    )*};
}

size_geometry! {
    "30B-A3B" => (32, 2048, 768, LAYERS);
    "235B-A22B" => (64, 4096, 1536, 94);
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

impl<const N: &'static str> TryFrom<Hf<Self, Extra<Self>>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Hf<Self, Extra<Self>>) -> io::Result<Self> {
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
    type Hf = Hf<Self, Extra<Self>>;
}

/// Canonical execution method for Qwen3 MoE BF16 grouped execution.
pub const fn method() -> Method {
    grouped_moe::method(Quantization::Bf16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Module;
    use crate::ops::linear::grouped_moe::DIRECT_SMALL_MAX_ROWS;
    use crate::schedule::algebra::{Engine, Mapping, Transfer, is_legal_convert};
    use crate::schedule::bridge::Scheduled;
    use crate::schedule::tagless::{Schedule, Trace};

    struct Route;
    impl Module<&i32, (), &mut ()> for Route {
        type Output = i32;
        fn forward(&self, _: &mut Device, _: (), _: &mut (), x: &i32) -> i32 {
            *x + 1
        }
    }

    struct ExpertsOp;
    impl Module<(&i32, &i32), (), &mut ()> for ExpertsOp {
        type Output = i32;
        fn forward(&self, _: &mut Device, _: (), _: &mut (), (x, r): (&i32, &i32)) -> i32 {
            x * r
        }
    }

    /// Qwen3 MoE's `(Mapping, Method)` Standard Form stays legal across row and chip counts and
    /// binds cleanly to `GroupedMlp` under `Scheduled`.
    #[test]
    fn standard_form_mapping_and_grouped_mlp() {
        for rows in [1, DIRECT_SMALL_MAX_ROWS, DIRECT_SMALL_MAX_ROWS + 1, 64] {
            for chips in [1, 2, 4] {
                assert!(mapping(rows, chips).is_legal());
            }
            assert!(!mapping(rows, 0).is_legal());
        }
        assert_eq!(
            method(),
            Method {
                engine: Engine::Main,
                quantization: Quantization::Bf16,
            }
        );
        assert_eq!(exchange_transfer(1), Transfer::Noop);
        assert_eq!(exchange_transfer(4), Transfer::Pdma);
        assert!(is_legal_convert(
            mapping(64, 1),
            mapping(64, 4),
            exchange_transfer(4)
        ));

        const MAP: Mapping = mapping(64, 4);
        const EXEC: Method = method();
        let step =
            Scheduled::<_, "qwen3_moe", MAP, EXEC>::new(
                GroupedMlp::<Route, ExpertsOp, EXPERTS, 8>::new(Route, ExpertsOp, ()),
            );
        let mut trace = Trace::new("qwen3_moe");
        let x = trace.param::<i32>("x", MAP);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(trace.block().stmts.len(), 1);
    }

    /// Qwen3-30B-A3B config parses its published geometry and refuses dense-only layers.
    #[test]
    fn config_accepts_30b_and_refuses_dense_layers() {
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
