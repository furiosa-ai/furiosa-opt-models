//! [`Load`] implementation for the language backbone.

use furiosa_opt_kernels::modules::language::Backbone;

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<Embedding: Load, Body: Load, Norm: Load> Load for Backbone<Embedding, Body, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embed_tokens = children.ask(l.field("embed_tokens", Embedding::load))?;
            let layers = children.ask(l.field("layers", |l| l.stacked(Body::load)))?;
            let norm = children.ask(l.field("norm", Norm::load))?;
            children.node(embed_tokens.zip(layers).zip(norm)).map(
                |((embed_tokens, layers), norm)| Self {
                    embed_tokens,
                    layers,
                    norm,
                },
            )
        })
    }
}
