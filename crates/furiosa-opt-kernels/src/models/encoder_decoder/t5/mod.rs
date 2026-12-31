//! T5: an encoder and a decoder with relative-position attention.
//!
//! - Checkpoints differ in their feed-forward, [`Dense`] around a ReLU or [`Gated`] by a GELU, and
//!   in their head: one that reads the shared token table scales the decoder's rows first.
//! - mT5 is the same model over a vocabulary of its own.
//! - Heads have 64 features, and 32 relative-position buckets reach 128 positions.

use crate::Module;
use crate::functional::linear::affine::{Inputs, Outputs};
use crate::models::encoder::NormalizedEncoder;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::glu::Glu;
use crate::modules::identity::{First, Identity};
use crate::modules::indexing::Store;
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::{attention, feedforward, language, multimodal, transformer};
use crate::tensor::memory::{Ids, Rows};
use crate::tensor::scalar::Scalar;
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub mod decoder;
pub mod relative;

axes![Head = 64, Buckets = 32, Vocabulary = 32128];

/// Encoder and decoder sharing projected source memory across decode calls; the env is the step's
/// positions, mask and source mask, a decoder layer's slot its self cache beside its cross memory.
pub type EncoderDecoder<E, D> = multimodal::EncoderDecoder<E, D>;

/// The model of `E` encoder and `D` decoder layers whose feed-forward is `F`, its head scaling the
/// decoder's rows by `S`: `Scale` when it reads the token table, or `()`.
pub type Model<Vocabulary, Width, KvWidth, Heads, F, S, const E: usize, const D: usize> =
    EncoderDecoder<
        Encoder<Vocabulary, Width, KvWidth, Heads, Buckets, F, E>,
        decoder::Model<Vocabulary, Width, KvWidth, Heads, Buckets, F, S, D>,
    >;

/// Encoder specialized to token width, attention geometry, and feed-forward form.
pub type Encoder<Vocabulary, Width, KvWidth, Heads, Buckets, F, const LAYERS: usize> = Body<
    Embedding<Vocabulary, Width>,
    [Layer<Width, KvWidth, Heads, F>; LAYERS],
    Norm<Width>,
    relative::Bias<relative::Table<Buckets, Heads>>,
>;

/// Token encoder sharing one relative-position bias across all layers.
#[derive(DeviceSend)]
pub struct Body<Embedding, Layers, Norm, Bias> {
    /// Shared token embedding table.
    pub embedding: Embedding,
    /// Pre-normalized attention and feed-forward layers.
    pub layers: Layers,
    /// Final per-row RMS normalization.
    pub norm: Norm,
    /// Relative-position table and bucket-distance configuration.
    pub bias: Bias,
}

/// The layers' attention reads the masked relative-position bias in its context.
impl<
    'c,
    Embedding,
    Layer,
    Norm,
    B,
    Width: AxisName,
    Count: AxisName,
    Heads: AxisName,
    const LAYERS: usize,
> Module<&'c mut Context<Width, Count, LAYERS>> for Body<Embedding, [Layer; LAYERS], Norm, B>
where
    Embedding: Module<&'c Ids<Count>, Output = Rows<f32, Count, Width>>,
    B: for<'x> Module<
            (&'x relative::Positions<&'x Ids<Count>>, &'x Mask<Count>),
            Output = Bias<Heads, Count>,
        >,
    Layer: for<'b> Module<
            (
                Rows<f32, Count, Width>,
                &'b attention::Context<&'static (), (), &'b Bias<Heads, Count>>,
            ),
            Output = Rows<f32, Count, Width>,
        >,
    Norm: for<'x> Module<&'x Rows<f32, Count, Width>, Output = Rows<f32, Count, Width>>,
{
    type Output = Rows<f32, Count, Width>;

    fn forward(
        &self,
        device: &mut Device,
        context: &'c mut Context<Width, Count, LAYERS>,
    ) -> Self::Output {
        let Context {
            tokens,
            positions,
            mask,
            features,
        } = context;
        let relative = relative::Positions {
            query: &*positions,
            key: &*positions,
        };
        let bias = self.bias.forward(&mut *device, (&relative, &*mask));
        let attention = attention::Context {
            positions: &(),
            write: (),
            read: &bias,
        };
        let mut hidden = self.embedding.forward(&mut *device, &*tokens);
        #[expect(
            clippy::needless_range_loop,
            reason = "device unrolling requires indexed loops"
        )]
        #[unroll]
        for index in 0..LAYERS {
            Store.forward(&mut *device, (&hidden, &mut features[index]));
            hidden = self.layers[index].forward(&mut *device, (hidden, &attention));
        }
        self.norm.forward(device, &hidden)
    }
}

/// Token lookup into the shared F32 embedding table.
pub type Embedding<Vocabulary, Width> =
    language::Embedding<Vocabulary, Width, m![1], HbmTensor<f32, m![1], m![Vocabulary, Width]>>;

type Layer<Width, KvWidth, Heads, F> = transformer::PreNorm<
    attention::Attention<
        attention::Positioned<attention::Projection<Linear<Width, KvWidth>>, First>,
        Identity,
        DotProduct<PhantomData<Heads>, Scalar<f32>>,
        Linear<KvWidth, Width>,
        "out_proj",
    >,
    F,
    Norm<Width>,
    Add,
>;

/// Bias-free F32 feature projection.
pub type Linear<In, Out> = linear::Linear<
    HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }, { Symbol<Inputs<In>> }]>,
    [HbmTensor<f32, m![1], m![{ Symbol<Outputs<Out>> }]>; 0],
>;

/// Per-row RMS normalization with a placed epsilon.
pub type Norm<Width> = RmsNorm<Width, Scalar<f32>, m![1], HbmTensor<f32, m![1], m![Width]>>;

/// Two-projection feed-forward residual branch.
pub type Dense<Width, Inner, A> = feedforward::Mlp<Linear<Width, Inner>, A, Linear<Inner, Width>>;

/// Feed-forward branch multiplying activated gate and up-projection features.
pub type Gated<Width, Inner, A> =
    Glu<Linear<Width, Inner>, A, Linear<Width, Inner>, Multiply, Linear<Inner, Width>>;

/// Additive query/key attention mask, with blocked entries set to negative infinity.
pub type Mask<Queries, Keys = Queries> = HbmTensor<f32, m![1], m![Queries, Keys]>;

/// Per-head relative-position bias after adding the attention mask.
pub type Bias<Heads, Queries, Keys = Queries> = HbmTensor<f32, m![1], m![Heads, Queries, Keys]>;

/// Query and key token positions used to select relative-position buckets.
pub type Positions<Queries, Keys> = relative::Positions<Ids<Queries>, Ids<Keys>>;

/// Encoder tokens, relative positions, additive mask, and writable layer captures.
#[derive(DeviceSend)]
pub struct Context<Width: AxisName, Count: AxisName, const LAYERS: usize> {
    /// Token indices into the shared embedding table.
    pub tokens: Ids<Count>,
    /// Token positions, which the relative-position bias reads for both queries and keys.
    pub positions: Ids<Count>,
    /// Additive attention mask broadcast across heads.
    pub mask: Mask<Count>,
    /// Captures retain layer inputs; the final normalized output is returned.
    pub features: [Rows<f32, Count, Width>; LAYERS],
}

/// Source: Transformers `src/transformers/models/t5/modeling_t5.py`.
/// Relative position bias belongs to attention; the learned table is shared across encoder layers.
pub type T5EncoderModel<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, const DEPTH: usize> =
    NormalizedEncoder<Embedding, Qkv, Attend, Project, Mlp, Norm, Add, DEPTH>;
