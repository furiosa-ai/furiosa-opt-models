//! [`Load`] implementation for the language backbone.

use furiosa_opt_kernels::modules::language::Backbone;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<Embedding: Load, Body: Load> Load for Backbone<Embedding, Body> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embed_tokens =
                children.ask(l.field("embed_tokens", "embed_tokens", Embedding::load))?;
            let layers = children.ask(l.layered("layers", "layers", Body::load))?;
            children
                .node(embed_tokens.zip(layers))
                .map(|(embed_tokens, layers)| Self {
                    embed_tokens,
                    layers,
                })
        })
    }
}
