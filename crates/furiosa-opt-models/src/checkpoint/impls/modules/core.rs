//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for core
//! transformer, residual, generic layer, and language modules.

use furiosa_opt_kernels::modules::{generic, language, residual, transformer};

use crate::Error;
use crate::checkpoint::{Children, Load, Loader};

parameters! {
    transformer::PreNorm<Attention, FeedForward, Norm, Add> {
        input_layernorm: Norm,
        self_attn: Attention,
        attention_add: Add = "",
        post_attention_layernorm: Norm,
        mlp: FeedForward,
        mlp_add: Add = "",
    }
}

parameters! {
    transformer::Gated<L> { 0: L = "" }
}

parameters! {
    transformer::BranchNorm<Attention, FeedForward, Norm, Add> {
        self_attn: Attention,
        post_attention_layernorm: Norm,
        attention_add: Add = "",
        mlp: FeedForward,
        post_feedforward_layernorm: Norm,
        mlp_add: Add = "",
    }
}

parameters! {
    transformer::SandwichNorm<Attention, FeedForward, Norm, Add> {
        input_layernorm: Norm,
        self_attn: Attention,
        post_attention_layernorm: Norm,
        attention_add: Add = "",
        pre_feedforward_layernorm: Norm,
        mlp: FeedForward,
        post_feedforward_layernorm: Norm,
        mlp_add: Add = "",
    }
}

parameters! {
    transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
        attention: Attention = "",
        attention_add: Add = "",
        attention_norm: AttentionNorm = "",
        feedforward: FeedForward = "",
        feedforward_add: Add = "",
        feedforward_norm: FeedForwardNorm = "",
    }
}

parameters! {
    transformer::ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add> {
        attention_norm: AttentionNorm = "",
        attention: Attention = "",
        feedforward_norm: FeedForwardNorm = "",
        feedforward: FeedForward = "",
        branch_add: Add = "",
        residual_add: Add = "",
    }
}

parameters! {
    transformer::Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add> {
        attention_norm: AttentionNorm = "",
        attention: Attention = "",
        attention_add: Add = "",
        feedforward_norm: FeedForwardNorm = "",
        feedforward: FeedForward = "",
        feedforward_add: Add = "",
    }
}

parameters! {
    transformer::Partition<Split, Left, Right, Merge> {
        split: Split = "",
        left: Left = "",
        right: Right = "",
        merge: Merge = "",
    }
}

parameters! {
    transformer::Unmasked<Attention> { 0: Attention = "" }
}

parameters! {
    residual::Residual<Norm, Branch, Add> {
        0: Norm = "",
        1: Branch = "",
        2: Add = "",
    }
}

parameters! {
    residual::Unnormed<Branch, Add> { 0: Branch = "", 1: Add = "" }
}

parameters! {
    residual::Sum<Parts, Merge> { 0: Parts = "", 1: Merge = "" }
}

parameters! {
    residual::Shortcut<Project, Add> { 0: Project = "", 1: Add = "" }
}

parameters! {
    residual::Gated<Weight, Activation, Mask, Add> {
        gate: Weight = "",
        activation: Activation = "",
        mask: Mask = "",
        add: Add = "",
    }
}

parameters! {
    residual::Scaled<Weight, Activation, Add> {
        weight: Weight = "",
        activation: Activation = "",
        add: Add = "",
    }
}

// generic::Layers

impl<C: Load, K: Load> Load for generic::Layers<C, K> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let layers = children.ask(l.layered("layers", "", C::load))?;
            let kind = children.ask(l.field("kind", "", K::load))?;
            children
                .node(layers.zip(kind))
                .map(|(layers, kind)| Self { layers, kind })
        })
    }
}

leaves! {
    generic::Layers<C, K> { layers: C, kind: K }
}

parameters! {
    generic::Rolled => Self,
    generic::Unrolled => Self,
}

/// Each layer reads under its position in the interleaved order.
impl<A: Load, B: Load, const F: usize, const S: usize, const ORDER: &'static [generic::Branch]> Load
    for generic::Interleave<([A; F], [B; S]), ORDER>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        fn at<T: Load, const N: usize>(
            loader: &mut Loader<'_>,
            positions: [usize; N],
        ) -> Result<[T; N], Error> {
            let mut children = Children::default();
            let layers = (positions.iter())
                .map(|position| {
                    let segment = position.to_string();
                    children.ask(loader.field(&segment, &segment, T::load))
                })
                .collect::<Result<Vec<_>, _>>()?;
            let layers = children.node(layers.into_iter().collect::<Option<Vec<T>>>())?;
            Ok(layers.try_into().ok().expect("one layer per position"))
        }

        loader.strict(|l| {
            let (first, second) = Self::POSITIONS;
            let mut children = Children::default();
            let first = children.ask(at(l, first))?;
            let second = children.ask(at(l, second))?;
            children
                .node(first.zip(second))
                .map(|layers| Self { layers })
        })
    }
}

leaves! {
    [C; const ORDER: &'static [generic::Branch]] generic::Interleave<C, ORDER>;
    In<X> = generic::Interleave<C::In<X>, ORDER>;
    { layers: C }
}

parameters! {
    language::Backbone<Embedding, Body> { embedding: Embedding = "", body: Body = "layers" }
}

parameters! {
    language::Normalized<Body, Norm> { body: Body = "", norm: Norm }
}

parameters! {
    language::Readout<Body, Head> { 0: Body = "", 1: Head = "" }
}

parameters! {
    language::FeatureHead<Body, Head> { body: Body = "", head: Head = "" }
}

parameters! {
    language::Pooler<Body, Head> { body: Body = "", head: Head = "" }
}

parameters! {
    language::SequenceHead<Pool, Score> { pool: Pool = "", score: Score = "" }
}

parameters! {
    language::MaskedHead<Projection, Activation, Norm, Head> {
        projection: Projection = "",
        activation: Activation = "",
        norm: Norm = "",
        head: Head = "",
    }
}

parameters! {
    language::ConditionedEmbedding<Embedding, Condition, Add> {
        embedding: Embedding = "",
        condition: Condition = "",
        add: Add = "",
    }
}
