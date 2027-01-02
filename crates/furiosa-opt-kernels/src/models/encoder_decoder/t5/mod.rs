//! T5: an encoder and a decoder with relative-position attention.
//!
//! - Checkpoints differ in their feed-forward, [`Dense`] around a ReLU or [`Gated`] by a GELU, and
//!   in their head: one that reads the shared token table scales the decoder's rows first.
//! - mT5 is the same model over a vocabulary of its own.
//! - Heads have 64 features, and 32 relative-position buckets reach 128 positions.

use crate::functional::linear::affine::{Inputs, Outputs};
use crate::modules::elementwise::Multiply;
use crate::modules::normalization::RmsNorm;
use crate::modules::{feedforward, language, linear, multimodal};
use crate::tensor::memory::Ids;
use crate::tensor::prelude::*;
use crate::tensor::scalar::Scalar;
use std::marker::PhantomData;

pub mod decoder;
pub mod encoder;

axes![Head = 64, Buckets = 32, Vocabulary = 32128];

/// Encoder and decoder sharing projected source memory across decode calls; the env is the step's
/// positions, mask and source mask, a decoder layer's slot its self cache beside its cross memory.
pub type EncoderDecoder<E, D> = multimodal::EncoderDecoder<E, D>;

/// The model of `E` encoder and `D` decoder layers whose feed-forward is `F`, its head scaling the
/// decoder's rows by `S`: `Scale` when it reads the token table, or `()`.
pub type Model<Vocabulary, Width, KvWidth, Heads, F, S, const E: usize, const D: usize> =
    EncoderDecoder<
        encoder::Encoder<Vocabulary, Width, KvWidth, Heads, Buckets, F, E>,
        decoder::Model<Vocabulary, Width, KvWidth, Heads, Buckets, F, S, D>,
    >;

/// Token lookup into the shared F32 embedding table.
pub type Embedding<Vocabulary, Width> =
    language::Embedding<Vocabulary, Width, m![1], HbmTensor<f32, m![1], m![Vocabulary, Width]>>;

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
pub type Gated<Width, Inner, A> = feedforward::Mlp<
    Linear<Width, Inner>,
    A,
    Linear<Inner, Width>,
    Linear<Width, Inner>,
    Multiply,
    "up_proj",
    "down_proj",
>;

/// Additive query/key attention mask, with blocked entries set to negative infinity.
pub type Mask<Queries, Keys = Queries> = HbmTensor<f32, m![1], m![Queries, Keys]>;

/// Per-head relative-position bias after adding the attention mask.
pub type Bias<Heads, Queries, Keys = Queries> = HbmTensor<f32, m![1], m![Heads, Queries, Keys]>;

/// Query and key token positions used to select relative-position buckets.
pub type Positions<Queries, Keys> = RelativePositions<Ids<Queries>, Ids<Keys>>;

// # Learned attention bias between explicit query and key positions

#[derive(Clone, Debug)]
pub struct Bucket<A>(PhantomData<A>);

impl<A: AxisName> AxisName for Bucket<A> {
    const NAME: Ident = Ident::new("Bucket");
    const SIZE: usize = A::SIZE;
}

pub type RelativeTable<Buckets, Heads> =
    HbmTensor<f32, m![1], m![{ Symbol<Bucket<Buckets>> }, Heads]>;

/// Explicit logical positions of query and key rows.
#[derive(Clone, DeviceSend)]
pub struct RelativePositions<Query, Key = Query> {
    /// Query token positions.
    pub query: Query,
    /// Key token positions.
    pub key: Key,
}

/// Look up learned logarithmic relative-position buckets and add the visibility mask.
/// `BIDIRECTIONAL` splits buckets by direction; false uses causal distances only.
#[derive(DeviceSend)]
pub struct RelativeBias<Weight, const BIDIRECTIONAL: bool = true> {
    /// Learned additive bias per bucket and head.
    pub weight: Weight,
    /// Distance in tokens at which the logarithmic bucket range saturates.
    pub distance: HbmTensor<i32, m![1], m![1]>,
}
