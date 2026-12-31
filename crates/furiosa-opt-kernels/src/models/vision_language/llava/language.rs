//! The language decoder uses the checkpoint's Llama namespace and dense projections.

use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::models::decoder;
use crate::models::decoder::ProjectedHeads;
use crate::models::decoder::mixtral::RowHead;
use crate::modules::activation::Silu;
use crate::modules::elementwise::Add;
use crate::modules::indexing::Scatter;
use crate::modules::language::Embedding;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::tensor::layout::Single;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

/// Token lookup, causal decoder stack, final normalization, and vocabulary head.
pub type Model =
    language::Decoder<Embedding<Vocabulary, Hidden>, [Layer; LAYERS], Norm, HeadProjection>;

/// Pre-normalized causal attention followed by a gated feed-forward residual.
pub(super) type Layer = PreNorm<
    attention::Attention<
        attention::Positioned<
            attention::Projection<
                Projection<QueryWidth, Queries>,
                Projection<KvWidth, Heads>,
                Projection<KvWidth, Heads>,
            >,
            Rotary<Head>,
        >,
        attention::KeyValue<Scatter, ()>,
        Attend,
        Linear<QueryWidth, Hidden>,
    >,
    decoder::FeedForward<Linear<Hidden, Intermediate>, Silu, Linear<Intermediate, Hidden>>,
    Norm,
    Add,
>;

type Projection<Width, Count> = ProjectedHeads<Linear<Hidden, Width>, m![Count, Head]>;

type Linear<I, O> = linear::Linear<HbmTensor<bf16, m![1], m![O, I]>, ()>;

// The kernel shares sixteen lanes among key/value heads and refuses this decoder's thirty-two.
type Attend = decoder::Attend<Heads, Single, Head, { geometry::scale(Head::SIZE) }>;

/// RMS normalization with the compiled checkpoint epsilon.
pub(super) type Norm = RmsNorm<Hidden, F32<{ EPSILON.to_bits() as usize }>>;

/// Bias-free vocabulary projection with singleton row axes removed.
pub type HeadProjection = RowHead<
    Hidden,
    Vocabulary,
    linear::Linear<
        HbmTensor<bf16, m![1], m![Vocabulary, Hidden]>,
        [HbmTensor<bf16, m![1], m![Vocabulary]>; 0],
    >,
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
