//! Mixtral, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature Mixtral does not serve.
//!
//! - Every size routes each row to 2 of 8 SwiGLU experts, the row's top two router probabilities
//!   renormalized.
//! - [`Model`] is the catalog's composition, over the [`DbrxForCausalLM`] template; MoE decoder
//!   families share its projection, router, expert MLP, config, and [`grouped_moe`] helpers.

use super::{Chunks, Geometry, Hf, Qwen2ForCausalLM};
pub use super::{Head, KvHeads};
use crate::models::{
    Family,
    config::{self, Absent, Literal},
};
use crate::modules::{
    attention, feedforward,
    feedforward::moe::{Normalize, Reduce, TopK},
};
pub use crate::ops::linear::grouped_moe::{exchange_transfer, mapping};
use crate::ops::{
    attention::{Attention, geometry, gqa::Cache},
    embedding::Embedding,
    index::scatter::Scatter,
    linear::{
        Affine, Experts,
        grouped_moe::{self, GroupedMoe},
    },
    normalization::RmsNorm,
    pointwise::{activation::Silu, add::Add, multiply::Multiply},
    rotary::Rotary,
    swiglu,
};
use crate::schedule::algebra::{Method, Quantization};
use crate::specialize::attention::Strategy;
use crate::tensor::{axis::Single, form::Weight, mapping::Reshape, memory::Memory, scalar::F32};
use crate::{Identity, Sequential, Then};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData, num::NonZeroUsize};

pub type Model = MoeModel<
    Size<"8x7B">,
    Qkv<Hidden, QueryWidth, KvWidth, Queries, Heads>,
    Router<Hidden, ExpertCount, Selected>,
    Linear<Hidden, Vocabulary>,
    LAYERS,
    EXPERTS,
    EPSILON,
>;

pub type Body = Model::Body;

/// Bucket-free grouped MoE combinator bound to Mixtral's 8 experts and top-2 routing.
pub type GroupedMlp<R, M> = GroupedMoe<EXPERTS, 2, R, M>;

pub(super) type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;
pub(super) type Matrix<I, O> =
    Affine<HbmTensor<bf16, m![1], m![O, I]>, [HbmTensor<bf16, m![1], m![O]>; 0]>;
pub(super) type Projection<H, W, C> = Sequential<Linear<H, W>, Reshape<m![C, Head]>>;
pub(super) type Qkv<H, QW, KW, Q, K> =
    attention::Projection<Projection<H, QW, Q>, Projection<H, KW, K>, Projection<H, KW, K>>;
pub(super) type Attend<K, G> = Attention<
    PhantomData<(K, G, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;
pub(super) type RawRouter<H, E, S> = Then<Then<Reshape<m![Single, H]>, Matrix<H, E>>, TopK<E, S>>;
pub(super) type Router<H, E, S> = Sequential<RawRouter<H, E, S>, (Identity, Normalize)>;
pub(super) type HeadProjection<H, V> =
    Sequential<Then<Reshape<m![Single, H]>, Matrix<H, V>>, Reshape<m![V]>>;
pub(super) type WeightNorm<W, X, const EPS: usize> =
    RmsNorm<W, EPS, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;
pub(super) type ExpertMlp<H, I, const E: usize> =
    feedforward::ExpertMlp<Experts<H, I, E>, Silu, Experts<H, I, E>, Multiply, Experts<I, H, E>>;

pub(super) type MoeModel<G, Q, R, Out, const N: usize, const E: usize, const EPS: usize> =
    DbrxForCausalLM<
        Embedding<<G as Geometry>::Vocabulary, <G as Geometry>::Hidden>,
        Q,
        Rotary<Head>,
        Scatter,
        (),
        Attend<<G as Geometry>::KvHeads, <G as Geometry>::Groups>,
        Linear<<G as Geometry>::Queries, <G as Geometry>::Hidden>,
        R,
        ExpertMlp<<G as Geometry>::Hidden, <G as Geometry>::Intermediate, E>,
        Reduce,
        RmsNorm<<G as Geometry>::Hidden, EPS>,
        Add,
        Out,
        N,
    >;

/// Source: vLLM `vllm/model_executor/models/dbrx.py`.
pub type DbrxForCausalLM<
    Embedding,
    Qkv,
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
> = Qwen2ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    feedforward::Routed<Router, Experts, Weighting>,
    Norm,
    Add,
    Head,
    DEPTH,
>;

pub const LAYERS: usize = 32;
pub const EXPERTS: usize = 8;

pub type Hidden = geometry::Hidden<4096>;
pub type Intermediate = swiglu::Intermediate<14336>;
pub type QueryWidth = geometry::QueryWidth<4096>;
pub type Heads = KvHeads;
pub type Groups = geometry::QueryGroups<4>;
axes![
    KvWidth = 1024,
    Queries = 32,
    Vocabulary = 32000,
    ExpertCount = 8,
    Selected = 2
];

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// Shared checkpoint fields for SwiGLU RoPE MoE decoders.
#[derive(Deserialize)]
pub(super) struct Common {
    #[serde(flatten, deserialize_with = "config::declared")]
    max_position_embeddings: NonZeroUsize,
    #[serde(default)]
    hidden_act: Literal<"silu">,
    #[serde(flatten, deserialize_with = "config::flattened")]
    rotary: config::decoder::Rotary,
}

impl Common {
    pub(super) fn check(self) -> io::Result<()> {
        let Self {
            max_position_embeddings,
            hidden_act: Literal,
            rotary: config::decoder::Rotary(_),
        } = self;
        config::maximum(
            "max_position_embeddings",
            max_position_embeddings.get(),
            Chunks::SIZE * Cache::SIZE,
        )
        .map(drop)
    }
}

/// A published Mixtral checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"8x7B"> {
    const SIZE: &'static str = "8x7B";
    const FAMILY: &'static str = "mixtral";
    type Queries = QueryWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = KvHeads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> = WeightNorm<W, X, EPSILON>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Family-specific fields of a Mixtral checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    num_local_experts: config::Size<ExpertCount>,
    num_experts_per_tok: config::Size<Selected>,
    #[serde(default)]
    sliding_window: Absent,
    #[serde(flatten, deserialize_with = "config::flattened")]
    common: Common,
}

impl<const N: &'static str> TryFrom<Hf<Self, Extra>> for Size<N>
where
    Self: Geometry,
{
    type Error = io::Error;

    fn try_from(hf: Hf<Self, Extra>) -> io::Result<Self> {
        hf.check()?;
        let Extra {
            num_local_experts: config::Size { .. },
            num_experts_per_tok: config::Size { .. },
            sliding_window: Absent,
            common,
        } = hf.extra;
        common.check()?;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Hf<Self, Extra>;
}

/// Canonical execution method for Mixtral BF16 grouped MoE.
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

    /// Mixtral's `(Mapping, Method)` Standard Form stays legal across row and chip counts and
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

        const MAP: Mapping = mapping(64, 1);
        const EXEC: Method = method();
        let step =
            Scheduled::<_, "mixtral_moe", MAP, EXEC>::new(GroupedMlp::new(Route, ExpertsOp, ()));
        let mut trace = Trace::new("mixtral");
        let x = trace.param::<i32>("x", MAP);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(trace.block().stmts.len(), 1);
    }

    /// Mixtral-8x7B config parses its published geometry and refuses mismatched expert counts.
    #[test]
    fn config_accepts_8x7b_and_refuses_mismatch() {
        let mut doc = serde_json::json!({
            "hidden_size": 4096, "intermediate_size": 14336, "num_hidden_layers": 32,
            "num_attention_heads": 32, "num_key_value_heads": 8, "vocab_size": 32000,
            "rms_norm_eps": 1e-5, "num_local_experts": 8, "num_experts_per_tok": 2,
            "max_position_embeddings": 32768, "hidden_act": "silu", "rope_theta": 1e6,
        });
        assert!(Size::<"8x7B">::parse(&doc).is_ok());
        doc["num_local_experts"] = serde_json::json!(16);
        assert_eq!(
            Size::<"8x7B">::parse(&doc).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }
}
