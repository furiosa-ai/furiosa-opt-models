//! [`Load`] implementations for core transformer, residual, and language modules.

use furiosa_opt_kernels::modules::{language, residual, transformer};

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

load_tree! {
    transformer::PreNorm<Attention, FeedForward, Norm, Add> [
        Attention: Load, FeedForward: Load, Norm: Load, Add: Load,
    ],
    transformer::Gated<L> [L: Load],
    transformer::SandwichNorm<Attention, FeedForward, Norm, Add> [
        Attention: Load, FeedForward: Load, Norm: Load, Add: Load,
    ],
    transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> [
        Attention: Load, FeedForward: Load, AttentionNorm: Load, FeedForwardNorm: Load, Add: Load,
    ],
    residual::Residual<Norm, Branch, Add> [Norm: Load, Branch: Load, Add: Load],
    residual::Unnormed<Branch, Add> [Branch: Load, Add: Load],
    residual::Shortcut<Project, Add> [Project: Load, Add: Load],
    residual::Gated<Weight, Activation, Mask, Add> [
        Weight: Load, Activation: Load, Mask: Load, Add: Load,
    ],
    residual::Weighted<Weight, Activation, Add> [Weight: Load, Activation: Load, Add: Load],
    language::Normalized<Body, Norm> [Body: Load, Norm: Load],
    language::Readout<Body, Head> [Body: Load, Head: Load],
    language::FeatureHead<Body, Head> [Body: Load, Head: Load],
    language::Pooler<Body, Head> [Body: Load, Head: Load],
    language::SequenceHead<Pool, Score> [Pool: Load, Score: Load],
    language::MaskedHead<Projection, Activation, Norm, Head> [
        Projection: Load, Activation: Load, Norm: Load, Head: Load,
    ],
    language::ConditionedEmbedding<Embedding, Condition, Add> [
        Embedding: Load, Condition: Load, Add: Load,
    ],
}

impl<Embedding: Load, Body: Load> Load for language::Backbone<Embedding, Body> {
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
