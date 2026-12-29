//! [`Load`] implementations for core transformer, residual, and language modules.

use furiosa_opt_kernels::modules::{language, residual, transformer};

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for transformer::PreNorm<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<L: Load> Load for transformer::Gated<L> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for transformer::SandwichNorm<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Attention: Load, FeedForward: Load, AttentionNorm: Load, FeedForwardNorm: Load, Add: Load> Load
    for transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Norm: Load, Branch: Load, Add: Load> Load for residual::Residual<Norm, Branch, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Branch: Load, Add: Load> Load for residual::Unnormed<Branch, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Project: Load, Add: Load> Load for residual::Shortcut<Project, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Weight: Load, Activation: Load, Mask: Load, Add: Load> Load
    for residual::Gated<Weight, Activation, Mask, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Weight: Load, Activation: Load, Add: Load> Load
    for residual::Weighted<Weight, Activation, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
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

impl<Body: Load, Norm: Load> Load for language::Normalized<Body, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Body: Load, Head: Load> Load for language::Readout<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Body: Load, Head: Load> Load for language::FeatureHead<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Body: Load, Head: Load> Load for language::Pooler<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Pool: Load, Score: Load> Load for language::SequenceHead<Pool, Score> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Projection: Load, Activation: Load, Norm: Load, Head: Load> Load
    for language::MaskedHead<Projection, Activation, Norm, Head>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}

impl<Embedding: Load, Condition: Load, Add: Load> Load
    for language::ConditionedEmbedding<Embedding, Condition, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.tree(Self::build)
    }
}
