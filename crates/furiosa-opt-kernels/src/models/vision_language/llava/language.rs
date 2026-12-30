//! The language decoder uses the checkpoint's Llama namespace and dense projections.

use crate::Module;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::activation::{Silu, swiglu};
use crate::functional::attention::geometry;
use crate::functional::attention::gqa::Read;
use crate::functional::embedding::Embedding;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::Affine;
use crate::functional::normalization::RmsNorm;
use crate::functional::rotary::Rotary;
use crate::functional::shape::Reshape;
use crate::models::decoder::ProjectedHeads;
use crate::modules::feedforward::glu::Glu;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::primitives::hardware::layout::Single;
use crate::tensor::cache::Blocks;
use furiosa_opt_std::prelude::*;

/// Token lookup, causal decoder stack, final normalization, and vocabulary head.
pub type Model =
    language::Decoder<Embedding<Vocabulary, Hidden>, [Layer; LAYERS], Norm, HeadProjection>;

/// Pre-normalized causal attention followed by a gated feed-forward residual.
pub(super) type Layer = PreNorm<
    attention::Cached<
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
    >,
    FeedForward,
    Norm,
    Add,
>;

type Projection<Width, Count> = ProjectedHeads<Linear<Hidden, Width>, m![Count, Head]>;

type Linear<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, ()>;

// The grouped-query kernel distributes KV heads over sixteen lanes; this decoder has thirty-two.
#[derive(Default, DeviceSend)]
pub struct Attend;

impl
    Module<(
        &HbmTensor<bf16, m![1], m![Queries, Head]>,
        &Blocks<Heads, Head>,
        &Read<Windows>,
    )> for Attend
{
    type Output = HbmTensor<bf16, m![1], m![Queries, Head]>;

    #[inline]
    fn forward(
        &self,
        _: &mut Device,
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
#[derive(DeviceSend)]
pub struct HeadProjection {
    pub matrix: HeadMatrix,
}

impl<I, Rows, Logits, Out> Module<I> for HeadProjection
where
    Reshape<m![Single, Hidden]>: Module<I, Output = Rows>,
    HeadMatrix: for<'x> Module<&'x Rows, Output = Logits>,
    Reshape<m![Vocabulary]>: Module<Logits, Output = Out>,
{
    type Output = Out;

    fn forward(&self, device: &mut Device, input: I) -> Out {
        let rows = Reshape::<m![Single, Hidden]>::default().forward(&mut *device, input);
        let logits = self.matrix.forward(&mut *device, &rows);
        Reshape::<m![Vocabulary]>::default().forward(device, logits)
    }
}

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
