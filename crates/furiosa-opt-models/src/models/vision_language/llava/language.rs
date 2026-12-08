//! The language decoder uses the checkpoint's Llama namespace and dense projections.

use crate::models::config::{self, Absent, AtMost, Constant, Disabled, Literal, Size};
use crate::models::decoder::attention::Qwen2Layer;
use crate::modules::{attention, feedforward::glu::Glu, language};
use crate::ops::attention::gqa::Read;
use crate::ops::embedding::Embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::rotary::Rotary;
use crate::ops::swiglu;
use crate::ops::{attention::geometry, linear::Affine, normalization::RmsNorm};
use crate::tensor::axis::Single;
use crate::tensor::cache::Blocks;
use crate::tensor::mapping::Reshape;
use crate::{Module, Sequential};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

/// Token lookup, causal decoder stack, final normalization, and vocabulary head.
pub type Model =
    language::Decoder<Embedding<Vocabulary, Hidden>, [Layer; LAYERS], Norm, HeadProjection>;

/// Pre-normalized causal attention followed by a gated feed-forward residual.
pub(super) type Layer = Qwen2Layer<
    attention::Projection<
        Projection<QueryWidth, Queries>,
        Projection<KvWidth, Heads>,
        Projection<KvWidth, Heads>,
    >,
    Rotary<Head>,
    Scatter,
    (),
    Attend,
    Linear<QueryWidth, Hidden>,
    FeedForward,
    Norm,
    Add,
>;

type Projection<Width, Count> = Sequential<Linear<Hidden, Width>, Reshape<m![Count, Head]>>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

// The grouped-query kernel distributes KV heads over sixteen lanes; this decoder has thirty-two.
#[derive(Default, DeviceSend)]
pub struct Attend;

impl<Env>
    Module<
        (
            &HbmTensor<bf16, m![1], m![Queries, Head]>,
            &Blocks<Heads, Head>,
            &Read<Windows>,
        ),
        Env,
        &mut (),
    > for Attend
{
    type Output = HbmTensor<bf16, m![1], m![Queries, Head]>;

    fn forward(
        &self,
        _: &mut Device,
        _: Env,
        _: &mut (),
        _: (
            &HbmTensor<bf16, m![1], m![Queries, Head]>,
            &Blocks<Heads, Head>,
            &Read<Windows>,
        ),
    ) -> Self::Output {
        todo!(
            "NPU paged multi-head attention with thirty-two KV heads and a 1/sqrt(128) score scale"
        )
    }
}

type FeedForward = Glu<
    Linear<Hidden, Intermediate>,
    Silu,
    Linear<Hidden, Intermediate>,
    Multiply,
    Linear<Intermediate, Hidden>,
>;

/// RMS normalization with the compiled checkpoint epsilon.
pub(super) type Norm = RmsNorm<Hidden, { EPSILON.to_bits() as usize }>;

/// Bias-free vocabulary projection with singleton row axes removed.
pub(super) type HeadProjection =
    Sequential<crate::Then<Reshape<m![Single, Hidden]>, HeadMatrix>, Reshape<m![Vocabulary]>>;

type HeadMatrix = Affine<
    HbmTensor<bf16, m![1], m![Vocabulary, Hidden]>,
    [HbmTensor<bf16, m![1], m![Vocabulary]>; 0],
>;

/// Number of causal decoder layers.
pub const LAYERS: usize = 32;

/// Width of each language hidden row.
pub type Hidden = geometry::Hidden<4096>;

/// Width of the gated feed-forward intermediate row.
pub type Intermediate = swiglu::Intermediate<11008>;

/// Combined feature width of all query heads.
pub type QueryWidth = geometry::QueryWidth<4096>;

/// Combined feature width of all key/value heads, equal to the query width.
pub type KvWidth = QueryWidth;

// Feature width of one attention head.
axes![Head = 128];

/// Key/value head count, equal to the query head count for this decoder.
pub type Heads = Queries;

axes![Queries = 32, Vocabulary = 32064, Windows = 8];

/// The `rms_norm_eps` the decoder is compiled with.
pub(super) const EPSILON: f32 = 1e-5;

/// `rope_theta`: the base of the decoder's rotation.
const THETA: f64 = 10000.0;

/// `max_position_embeddings`: the positions the decoder serves.
const POSITIONS: usize = 4096;

/// Language half of a LLaVA checkpoint; absent keys hold `LlamaConfig`'s defaults.
#[derive(Deserialize)]
pub struct Hf {
    #[serde(default)]
    model_type: Literal<"llama">,
    #[serde(default)]
    hidden_size: Size<Hidden>,
    #[serde(default)]
    intermediate_size: Size<Intermediate>,
    #[serde(default)]
    num_hidden_layers: Constant<LAYERS>,
    #[serde(default)]
    num_attention_heads: Size<Queries>,
    #[serde(default)]
    num_key_value_heads: Size<Heads>,
    #[serde(default)]
    head_dim: Size<Head>,
    #[serde(default)]
    vocab_size: Option<AtMost<Vocabulary>>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    rope_scaling: Absent,
    #[serde(default)]
    rope_parameters: Option<Rope>,
    #[serde(default)]
    hidden_act: Literal<"silu">,
    #[serde(default)]
    attention_bias: Disabled,
    #[serde(default)]
    mlp_bias: Disabled,
    #[serde(default)]
    tie_word_embeddings: Disabled,
}

#[derive(Deserialize)]
struct Rope {
    rope_type: Literal<"default">,
    rope_theta: Option<f64>,
}

impl Hf {
    pub fn check(&self) -> io::Result<()> {
        let Self {
            model_type: Literal,
            hidden_size: Size { .. },
            intermediate_size: Size { .. },
            num_hidden_layers: Constant,
            num_attention_heads: Size { .. },
            num_key_value_heads: Size { .. },
            head_dim: Size { .. },
            vocab_size,
            rms_norm_eps,
            max_position_embeddings,
            rope_theta,
            rope_scaling: Absent,
            rope_parameters,
            hidden_act: Literal,
            attention_bias: Disabled,
            mlp_bias: Disabled,
            tie_word_embeddings: Disabled,
        } = self;
        let _ = vocab_size.as_ref().map(AtMost::get);
        config::compiled("rms_norm_eps", rms_norm_eps.unwrap_or(1e-6), EPSILON)?;
        let theta = rope_parameters
            .as_ref()
            .and_then(|rope| {
                let Literal = rope.rope_type;
                rope.rope_theta
            })
            .or(*rope_theta)
            .unwrap_or(THETA);
        config::compiled("rope_theta", theta, THETA)?;
        config::maximum(
            "max_position_embeddings",
            max_position_embeddings.unwrap_or(2048),
            POSITIONS,
        )?;
        Ok(())
    }
}
