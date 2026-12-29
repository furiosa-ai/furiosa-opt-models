//! [`Load`] implementation for the language backbone.

use furiosa_opt_kernels::modules::language::Backbone;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<Embedding: Load, Body: Load> Load for Backbone<Embedding, Body> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embedding = children.ask(l.field("embedding", "embed_tokens", Embedding::load))?;
            let body = children.ask(l.layered("body", "layers", Body::load))?;
            children
                .node(embedding.zip(body))
                .map(|(embedding, body)| Self { embedding, body })
        })
    }
}
