//! Language model structure: embeddings, context-bearing bodies, final normalization and heads.

use crate::Module;
use crate::tensor::Chip;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::Value;
pub use backbone::Backbone;
pub use embedding::{ConditionedEmbedding, Embedding, Embeddings, Factorized, Lookup};
use furiosa_opt_std::prelude::*;
pub use head::argmax::{Argmax, ScatterMax};
pub use head::{
    Classifier, FeatureHead, Greedy, MaskedHead, Pooler, Readout, SelectRow, Selected, SequenceHead,
};
pub use layers::Stacked;
use std::marker::PhantomData;

mod backbone;
mod embedding;
mod head;
mod layers;

/// Device operands of one packed prefix of at most `R` rows on the chips `Chips`: its tokens, its
/// live row count, and the cache operands that hold its logical history.
#[derive(DeviceSend)]
pub struct Input<R, Tokens, Cache, Chips: M = Chip> {
    pub(crate) tokens: Tokens,
    pub(crate) count: Value<Chips>,
    pub(crate) cache: Cache,
    pub(crate) rows: PhantomData<R>,
}

impl<R, Tokens, Cache, Chips: M> Input<R, Tokens, Cache, Chips> {
    pub const fn new(tokens: Tokens, count: Value<Chips>, cache: Cache) -> Self {
        Self {
            tokens,
            count,
            cache,
            rows: PhantomData,
        }
    }
}

/// What a call's leaves read: the context its preparation computed and its tokens.
pub struct Call<'c, C, T> {
    pub(crate) context: &'c C,
    pub(crate) tokens: &'c T,
}

impl<C, T> Clone for Call<'_, C, T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<C, T> Copy for Call<'_, C, T> {}

/// Normalizes the body's final hidden values before any readout; the norm is its checkpoint's
/// `norm`.
#[derive(Clone, DeviceSend, Transfer)]
pub struct Normalized<Body, Norm> {
    #[transfer(flatten)]
    pub body: Body,
    pub norm: Norm,
}

impl<Body, Norm> Normalized<Body, Norm> {
    pub const fn new(body: Body, norm: Norm) -> Self {
        Self { body, norm }
    }
}

impl<Args, Y, Z, Body, Norm> Module<Args> for Normalized<Body, Norm>
where
    Body: Module<Args, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, args: Args) -> Z {
        let hidden = self.body.forward(&mut *device, args);
        self.norm.forward(device, &hidden)
    }
}

/// Embedding and context-bearing layers followed by final normalization and a language head.
pub type Decoder<Embedding, Layers, Norm, Head> =
    Readout<Normalized<Backbone<Embedding, Layers>, Norm>, Head>;

/// The attention and recurrent layers of a hybrid decoder, each kind in checkpoint order; the
/// model's `forward` runs them in the order its checkpoint interleaves them.
#[derive(DeviceSend, Transfer)]
pub struct HybridLayers<Attention, Recurrent> {
    pub attention: Attention,
    pub recurrent: Recurrent,
}
