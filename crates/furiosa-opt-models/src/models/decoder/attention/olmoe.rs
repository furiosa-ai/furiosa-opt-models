//! OLMoE, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature OLMoE does not serve.
//!
//! - Every size normalizes its queries and keys over their whole projection width, and routes each
//!   row to 8 of 64 SwiGLU experts, weighed by their router probabilities as they are.
//! - [`Model`] is the catalog's composition, over the shared MoE template.

pub use super::Head;
use super::mixtral::{Common, HeadProjection, Linear, MoeModel, Projection, RawRouter, WeightNorm};
use super::{Geometry, Hf};
use crate::models::{
    Family,
    config::{self, Absent, Disabled},
};
use crate::modules::attention;
pub use crate::ops::linear::grouped_moe::{exchange_transfer, mapping};
use crate::ops::{
    attention::geometry,
    linear::grouped_moe::{self, GroupedMoe},
    normalization::RmsNorm,
    swiglu,
};
use crate::schedule::algebra::{Method, Quantization};
use crate::tensor::{mapping::Reshape, memory::Memory};
use crate::{Sequential, Then};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

pub type Model = MoeModel<
    Size<"1B-7B">,
    Qkv,
    RawRouter<Hidden, ExpertCount, Selected>,
    HeadProjection<Hidden, Vocabulary>,
    LAYERS,
    EXPERTS,
    EPSILON,
>;

pub type Body = Model::Body;

/// Bucket-free grouped MoE combinator bound to OLMoE's 64 experts and top-8 routing.
pub type GroupedMlp<R, M> = GroupedMoe<EXPERTS, 8, R, M>;

type Qkv = attention::Projection<
    NormalizedProjection<QueryWidth, Queries>,
    NormalizedProjection<KvWidth, Heads>,
    Projection<Hidden, KvWidth, Heads>,
>;

type NormalizedProjection<Width, Count> =
    Sequential<Then<Linear<Hidden, Width>, RmsNorm<Width, EPSILON>>, Reshape<m![Count, Head]>>;

pub const LAYERS: usize = 16;
pub const EXPERTS: usize = 64;

pub type Hidden = geometry::Hidden<2048>;
pub type Intermediate = swiglu::Intermediate<1024>;
pub type QueryWidth = geometry::QueryWidth<2048>;
pub type Groups = geometry::QueryGroups<1>;
axes![
    KvWidth = 2048,
    KvHeads = 16,
    Queries = 16,
    Vocabulary = 50304,
    ExpertCount = 64,
    Selected = 8
];
pub type Heads = KvHeads;

const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// A published OLMoE checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

impl Geometry for Size<"1B-7B"> {
    const SIZE: &'static str = "1B-7B";
    const FAMILY: &'static str = "olmoe";
    type Queries = QueryWidth;
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type KvHeads = Heads;
    type Groups = Groups;
    type Head = Head;
    type Layers<L> = [L; LAYERS];
    type Norm<W: AxisName, X: Memory> = WeightNorm<W, X, EPSILON>;
    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Family-specific fields of an OLMoE checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    num_experts: config::Size<ExpertCount>,
    num_experts_per_tok: config::Size<Selected>,
    #[serde(default)]
    norm_topk_prob: Disabled,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    clip_qkv: Absent,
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
            num_experts: config::Size { .. },
            num_experts_per_tok: config::Size { .. },
            norm_topk_prob: Disabled,
            attention_bias: Disabled,
            clip_qkv: Absent,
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

/// Canonical execution method for OLMoE BF16 grouped MoE.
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

    /// OLMoE's `(Mapping, Method)` Standard Form stays legal across row and chip counts and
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
            Scheduled::<_, "olmoe_moe", MAP, EXEC>::new(GroupedMlp::new(Route, ExpertsOp, ()));
        let mut trace = Trace::new("olmoe");
        let x = trace.param::<i32>("x", MAP);
        let y = trace.run(&step, x);
        trace.finish(y);
        assert_eq!(trace.block().stmts.len(), 1);
    }

    /// OLMoE-1B-7B config parses its published geometry and refuses renormalized routing.
    #[test]
    fn config_accepts_1b_7b_and_refuses_renorm() {
        let mut doc = serde_json::json!({
            "hidden_size": 2048, "intermediate_size": 1024, "num_hidden_layers": 16,
            "num_attention_heads": 16, "num_key_value_heads": 16, "vocab_size": 50304,
            "rms_norm_eps": 1e-5, "num_experts": 64, "num_experts_per_tok": 8,
            "max_position_embeddings": 4096, "hidden_act": "silu", "rope_theta": 1e4,
        });
        assert!(Size::<"1B-7B">::parse(&doc).is_ok());
        doc["norm_topk_prob"] = serde_json::json!(true);
        assert_eq!(
            Size::<"1B-7B">::parse(&doc).err().unwrap().kind(),
            io::ErrorKind::Unsupported
        );
    }
}
