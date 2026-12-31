//! Language model structure: embeddings, context-bearing bodies, final normalization and heads.

use crate::Module;
use crate::tensor::memory::Transfer;
pub use backbone::Backbone;
pub use embedding::{ConditionedEmbedding, Embedding};
use furiosa_opt_std::prelude::*;
pub use head::argmax::Argmax;
pub use head::{Classifier, FeatureHead, Greedy, Pooler, Readout, SelectRow, Selected};
pub use layers::Stacked;

mod backbone;
mod embedding;
mod head;
mod layers;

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
