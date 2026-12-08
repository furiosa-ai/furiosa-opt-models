//! OLMoE, by published size: a size's [`Geometry`] is what its checkpoints declare, and its
//! [`Family`] refuses a value the size does not hold or a feature OLMoE does not serve.
//!
//! - Every size normalizes its queries and keys over their whole projection width, and routes each
//!   row to 8 of 64 SwiGLU experts, weighed by their router probabilities as they are.
//! - [`Model`] is the catalog's composition, over the [`DbrxForCausalLM`] template.

use crate::models::decoder::attention::{Chunks, Geometry, Hf, mixtral::DbrxForCausalLM};
use crate::models::{
    Family,
    config::{self, Absent, Disabled, Literal},
};
use crate::modules::feedforward::moe::Reduce;
use crate::modules::feedforward::moe::TopK;
use crate::modules::{attention, feedforward};
use crate::ops::attention::Attention;
use crate::ops::embedding::Embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::rotary::Rotary;
use crate::ops::swiglu;
use crate::ops::{
    attention::{geometry, gqa::Cache},
    linear::{Affine, Experts},
    normalization::RmsNorm,
};
use crate::specialize::attention::Strategy;
use crate::tensor::form::Weight;
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::Memory;
use crate::tensor::{axis::Single, scalar::F32};
use crate::{Sequential, Then};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::{io, marker::PhantomData};

pub type Model = DbrxForCausalLM<
    Embedding<Vocabulary, Hidden>,
    Qkv,
    Rotary<Head>,
    Scatter,
    (),
    Attend,
    Linear<QueryWidth, Hidden>,
    Router,
    ExpertMlp,
    Reduce,
    Norm,
    Add,
    HeadProjection,
    LAYERS,
>;

pub type Body = Model::Body;

type Qkv = attention::Projection<
    NormalizedProjection<QueryWidth, Queries>,
    NormalizedProjection<KvWidth, Heads>,
    Projection<KvWidth, Heads>,
>;

type NormalizedProjection<Width, Count> = Sequential<
    Then<Linear<Hidden, Width>, RmsNorm<Width, { 1e-5_f32.to_bits() as usize }>>,
    Reshape<m![Count, Head]>,
>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

type Projection<Width, Count> = Sequential<Linear<Hidden, Width>, Reshape<m![Count, Head]>>;

type Attend = Attention<
    PhantomData<(Heads, Groups, Head)>,
    F32<{ geometry::scale(Head::SIZE) }>,
    { Strategy::Windows },
>;

type Router = Then<Then<Reshape<m![Single, Hidden]>, Gate>, TopK<ExpertCount, Selected>>;

type Gate = Affine<
    HbmTensor<bf16, m![1], m![ExpertCount, Hidden]>,
    [HbmTensor<bf16, m![1], m![ExpertCount]>; 0],
>;

type ExpertMlp = feedforward::ExpertMlp<
    Experts<Hidden, Intermediate, EXPERTS>,
    Silu,
    Experts<Hidden, Intermediate, EXPERTS>,
    Multiply,
    Experts<Intermediate, Hidden, EXPERTS>,
>;

type Norm = RmsNorm<Hidden, { 1e-5_f32.to_bits() as usize }>;

type HeadProjection =
    Sequential<Then<Reshape<m![Single, Hidden]>, HeadMatrix>, Reshape<m![Vocabulary]>>;

type HeadMatrix = Affine<
    HbmTensor<bf16, m![1], m![Vocabulary, Hidden]>,
    [HbmTensor<bf16, m![1], m![Vocabulary]>; 0],
>;

pub const LAYERS: usize = 16;
pub const EXPERTS: usize = 64;

pub type Hidden = geometry::Hidden<2048>;
pub type Intermediate = swiglu::Intermediate<1024>;
pub type QueryWidth = geometry::QueryWidth<2048>;

axes![KvWidth = 2048, Head = 128];

#[derive(Clone, Debug)]
pub struct Heads;

impl AxisName for Heads {
    const NAME: Ident = Ident::new("KvHeads");
    const SIZE: usize = 16;
}

pub type Groups = geometry::QueryGroups<1>;

axes![Queries = 16, Vocabulary = 50304];

#[derive(Clone, Debug)]
pub struct ExpertCount;

impl AxisName for ExpertCount {
    const NAME: Ident = Ident::new("ExpertCount");
    const SIZE: usize = EXPERTS;
}

axes![Selected = 8];

/// A published OLMoE checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-5_f32.to_bits() as usize;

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
    type Norm<W: AxisName, X: Memory> =
        RmsNorm<W, EPSILON, m![1], Weight<m![W], m![1], <X as Memory>::Tensor<bf16, m![1], m![W]>>>;

    const LAYERS: usize = LAYERS;
    const EPSILON: usize = EPSILON;
    const TIED_EMBEDDINGS: bool = false;
}

/// Family-specific fields of an OLMoE checkpoint.
#[derive(Deserialize)]
pub struct Extra {
    num_experts: config::Size<ExpertCount>,
    num_experts_per_tok: config::Size<Selected>,
    #[serde(flatten, deserialize_with = "config::declared")]
    max_position_embeddings: std::num::NonZeroUsize,
    #[serde(default)]
    hidden_act: Literal<"silu">,
    #[serde(default)]
    norm_topk_prob: Disabled,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    clip_qkv: Absent,
    #[serde(flatten, deserialize_with = "config::flattened")]
    rotary: config::decoder::Rotary,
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
            max_position_embeddings,
            hidden_act: Literal,
            norm_topk_prob: Disabled,
            attention_bias: Disabled,
            clip_qkv: Absent,
            rotary: config::decoder::Rotary(_),
        } = hf.extra;
        config::maximum(
            "max_position_embeddings",
            max_position_embeddings.get(),
            Chunks::SIZE * Cache::SIZE,
        )?;
        Ok(Size)
    }
}

impl<const N: &'static str> Family for Size<N>
where
    Self: Geometry,
{
    type Hf = Hf<Self, Extra>;
}
