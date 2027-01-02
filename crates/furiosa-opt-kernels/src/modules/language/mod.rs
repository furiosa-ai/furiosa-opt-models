//! Language model structure: embeddings, context-bearing bodies, final normalization and heads.

pub use backbone::Backbone;
pub use embedding::{Embedding, Engram};
pub use head::{Classifier, Pooler, Readout, Selected};

mod backbone;
mod embedding;
mod head;
mod layers;

/// Embedding and context-bearing layers followed by final normalization and a language head.
pub type Decoder<Embedding, Layers, Norm, Head> = Readout<Backbone<Embedding, Layers, Norm>, Head>;
