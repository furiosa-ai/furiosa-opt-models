//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for core transformer,
//! residual, generic layer, and language module combinators.

use furiosa_opt_kernels::modules::{generic, language, residual, transformer};
use furiosa_opt_kernels::tensor::memory::Memory;

use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};

// transformer::PreNorm

impl<Attention: Footprint, FeedForward: Footprint, Norm: Footprint, Add: Footprint> Footprint
    for transformer::PreNorm<Attention, FeedForward, Norm, Add>
{
    const SIZE: usize =
        Norm::SIZE + Attention::SIZE + Add::SIZE + Norm::SIZE + FeedForward::SIZE + Add::SIZE;
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for transformer::PreNorm<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input_layernorm =
                children.ask(l.field("input_layernorm", "input_layernorm", Norm::load))?;
            let self_attn = children.ask(l.field("self_attn", "self_attn", Attention::load))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let post_attention_layernorm = children.ask(l.field(
                "post_attention_layernorm",
                "post_attention_layernorm",
                Norm::load,
            ))?;
            let mlp = children.ask(l.field("mlp", "mlp", FeedForward::load))?;
            let mlp_add = children.ask(l.field("mlp_add", "", Add::load))?;
            let node = match (
                input_layernorm,
                self_attn,
                attention_add,
                post_attention_layernorm,
                mlp,
                mlp_add,
            ) {
                (
                    Some(input_layernorm),
                    Some(self_attn),
                    Some(attention_add),
                    Some(post_attention_layernorm),
                    Some(mlp),
                    Some(mlp_add),
                ) => Some(Self {
                    input_layernorm,
                    self_attn,
                    attention_add,
                    post_attention_layernorm,
                    mlp,
                    mlp_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Attention: Transfer, FeedForward: Transfer, Norm: Transfer, Add: Transfer> Transfer
    for transformer::PreNorm<Attention, FeedForward, Norm, Add>
{
    type In<X: Memory> =
        transformer::PreNorm<Attention::In<X>, FeedForward::In<X>, Norm::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input_layernorm = path.push("input_layernorm", |p| {
            Norm::map::<From, To, O>(&from.input_layernorm, op, p)
        })?;
        let self_attn = path.push("self_attn", |p| {
            Attention::map::<From, To, O>(&from.self_attn, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::map::<From, To, O>(&from.post_attention_layernorm, op, p)
        })?;
        let mlp = path.push("mlp", |p| FeedForward::map::<From, To, O>(&from.mlp, op, p))?;
        let mlp_add = path.push("mlp_add", |p| Add::map::<From, To, O>(&from.mlp_add, op, p))?;
        Ok(transformer::PreNorm {
            input_layernorm,
            self_attn,
            attention_add,
            post_attention_layernorm,
            mlp,
            mlp_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input_layernorm = path.push("input_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.input_layernorm, &patch.input_layernorm, op, p)
        })?;
        let self_attn = path.push("self_attn", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.self_attn, &patch.self_attn, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        let mlp = path.push("mlp", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.mlp, &patch.mlp, op, p)
        })?;
        let mlp_add = path.push("mlp_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.mlp_add, &patch.mlp_add, op, p)
        })?;
        Ok(transformer::PreNorm {
            input_layernorm,
            self_attn,
            attention_add,
            post_attention_layernorm,
            mlp,
            mlp_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.input_layernorm,
                &patch.input_layernorm,
                op,
                p,
            )
        })?;
        path.push("self_attn", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.self_attn, &patch.self_attn, op, p)
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("post_attention_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        path.push("mlp", |p| {
            FeedForward::overwrite::<Target, Patch, O>(&mut target.mlp, &patch.mlp, op, p)
        })?;
        path.push("mlp_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.mlp_add, &patch.mlp_add, op, p)
        })
    }
}

// transformer::Gated

impl<L: Footprint> Footprint for transformer::Gated<L> {
    const SIZE: usize = L::SIZE;
}

impl<L: Load> Load for transformer::Gated<L> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", L::load).map(Self))
    }
}

impl<L: Transfer> Transfer for transformer::Gated<L> {
    type In<X: Memory> = transformer::Gated<L::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| L::map::<From, To, O>(&from.0, op, p))
            .map(transformer::Gated)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            L::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(transformer::Gated)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            L::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// transformer::BranchNorm

impl<Attention: Footprint, FeedForward: Footprint, Norm: Footprint, Add: Footprint> Footprint
    for transformer::BranchNorm<Attention, FeedForward, Norm, Add>
{
    const SIZE: usize =
        Attention::SIZE + Norm::SIZE + Add::SIZE + FeedForward::SIZE + Norm::SIZE + Add::SIZE;
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for transformer::BranchNorm<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let self_attn = children.ask(l.field("self_attn", "self_attn", Attention::load))?;
            let post_attention_layernorm = children.ask(l.field(
                "post_attention_layernorm",
                "post_attention_layernorm",
                Norm::load,
            ))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let mlp = children.ask(l.field("mlp", "mlp", FeedForward::load))?;
            let post_feedforward_layernorm = children.ask(l.field(
                "post_feedforward_layernorm",
                "post_feedforward_layernorm",
                Norm::load,
            ))?;
            let mlp_add = children.ask(l.field("mlp_add", "", Add::load))?;
            let node = match (
                self_attn,
                post_attention_layernorm,
                attention_add,
                mlp,
                post_feedforward_layernorm,
                mlp_add,
            ) {
                (
                    Some(self_attn),
                    Some(post_attention_layernorm),
                    Some(attention_add),
                    Some(mlp),
                    Some(post_feedforward_layernorm),
                    Some(mlp_add),
                ) => Some(Self {
                    self_attn,
                    post_attention_layernorm,
                    attention_add,
                    mlp,
                    post_feedforward_layernorm,
                    mlp_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Attention: Transfer, FeedForward: Transfer, Norm: Transfer, Add: Transfer> Transfer
    for transformer::BranchNorm<Attention, FeedForward, Norm, Add>
{
    type In<X: Memory> =
        transformer::BranchNorm<Attention::In<X>, FeedForward::In<X>, Norm::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let self_attn = path.push("self_attn", |p| {
            Attention::map::<From, To, O>(&from.self_attn, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::map::<From, To, O>(&from.post_attention_layernorm, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let mlp = path.push("mlp", |p| FeedForward::map::<From, To, O>(&from.mlp, op, p))?;
        let post_feedforward_layernorm = path.push("post_feedforward_layernorm", |p| {
            Norm::map::<From, To, O>(&from.post_feedforward_layernorm, op, p)
        })?;
        let mlp_add = path.push("mlp_add", |p| Add::map::<From, To, O>(&from.mlp_add, op, p))?;
        Ok(transformer::BranchNorm {
            self_attn,
            post_attention_layernorm,
            attention_add,
            mlp,
            post_feedforward_layernorm,
            mlp_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let self_attn = path.push("self_attn", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.self_attn, &patch.self_attn, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let mlp = path.push("mlp", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.mlp, &patch.mlp, op, p)
        })?;
        let post_feedforward_layernorm = path.push("post_feedforward_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.post_feedforward_layernorm,
                &patch.post_feedforward_layernorm,
                op,
                p,
            )
        })?;
        let mlp_add = path.push("mlp_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.mlp_add, &patch.mlp_add, op, p)
        })?;
        Ok(transformer::BranchNorm {
            self_attn,
            post_attention_layernorm,
            attention_add,
            mlp,
            post_feedforward_layernorm,
            mlp_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("self_attn", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.self_attn, &patch.self_attn, op, p)
        })?;
        path.push("post_attention_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("mlp", |p| {
            FeedForward::overwrite::<Target, Patch, O>(&mut target.mlp, &patch.mlp, op, p)
        })?;
        path.push("post_feedforward_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.post_feedforward_layernorm,
                &patch.post_feedforward_layernorm,
                op,
                p,
            )
        })?;
        path.push("mlp_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.mlp_add, &patch.mlp_add, op, p)
        })
    }
}

// transformer::SandwichNorm

impl<Attention: Footprint, FeedForward: Footprint, Norm: Footprint, Add: Footprint> Footprint
    for transformer::SandwichNorm<Attention, FeedForward, Norm, Add>
{
    const SIZE: usize = Norm::SIZE
        + Attention::SIZE
        + Norm::SIZE
        + Add::SIZE
        + Norm::SIZE
        + FeedForward::SIZE
        + Norm::SIZE
        + Add::SIZE;
}

impl<Attention: Load, FeedForward: Load, Norm: Load, Add: Load> Load
    for transformer::SandwichNorm<Attention, FeedForward, Norm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let input_layernorm =
                children.ask(l.field("input_layernorm", "input_layernorm", Norm::load))?;
            let self_attn = children.ask(l.field("self_attn", "self_attn", Attention::load))?;
            let post_attention_layernorm = children.ask(l.field(
                "post_attention_layernorm",
                "post_attention_layernorm",
                Norm::load,
            ))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let pre_feedforward_layernorm = children.ask(l.field(
                "pre_feedforward_layernorm",
                "pre_feedforward_layernorm",
                Norm::load,
            ))?;
            let mlp = children.ask(l.field("mlp", "mlp", FeedForward::load))?;
            let post_feedforward_layernorm = children.ask(l.field(
                "post_feedforward_layernorm",
                "post_feedforward_layernorm",
                Norm::load,
            ))?;
            let mlp_add = children.ask(l.field("mlp_add", "", Add::load))?;
            let node = match (
                input_layernorm,
                self_attn,
                post_attention_layernorm,
                attention_add,
                pre_feedforward_layernorm,
                mlp,
                post_feedforward_layernorm,
                mlp_add,
            ) {
                (
                    Some(input_layernorm),
                    Some(self_attn),
                    Some(post_attention_layernorm),
                    Some(attention_add),
                    Some(pre_feedforward_layernorm),
                    Some(mlp),
                    Some(post_feedforward_layernorm),
                    Some(mlp_add),
                ) => Some(Self {
                    input_layernorm,
                    self_attn,
                    post_attention_layernorm,
                    attention_add,
                    pre_feedforward_layernorm,
                    mlp,
                    post_feedforward_layernorm,
                    mlp_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Attention: Transfer, FeedForward: Transfer, Norm: Transfer, Add: Transfer> Transfer
    for transformer::SandwichNorm<Attention, FeedForward, Norm, Add>
{
    type In<X: Memory> =
        transformer::SandwichNorm<Attention::In<X>, FeedForward::In<X>, Norm::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let input_layernorm = path.push("input_layernorm", |p| {
            Norm::map::<From, To, O>(&from.input_layernorm, op, p)
        })?;
        let self_attn = path.push("self_attn", |p| {
            Attention::map::<From, To, O>(&from.self_attn, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::map::<From, To, O>(&from.post_attention_layernorm, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let pre_feedforward_layernorm = path.push("pre_feedforward_layernorm", |p| {
            Norm::map::<From, To, O>(&from.pre_feedforward_layernorm, op, p)
        })?;
        let mlp = path.push("mlp", |p| FeedForward::map::<From, To, O>(&from.mlp, op, p))?;
        let post_feedforward_layernorm = path.push("post_feedforward_layernorm", |p| {
            Norm::map::<From, To, O>(&from.post_feedforward_layernorm, op, p)
        })?;
        let mlp_add = path.push("mlp_add", |p| Add::map::<From, To, O>(&from.mlp_add, op, p))?;
        Ok(transformer::SandwichNorm {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            attention_add,
            pre_feedforward_layernorm,
            mlp,
            post_feedforward_layernorm,
            mlp_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let input_layernorm = path.push("input_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.input_layernorm, &patch.input_layernorm, op, p)
        })?;
        let self_attn = path.push("self_attn", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.self_attn, &patch.self_attn, op, p)
        })?;
        let post_attention_layernorm = path.push("post_attention_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let pre_feedforward_layernorm = path.push("pre_feedforward_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.pre_feedforward_layernorm,
                &patch.pre_feedforward_layernorm,
                op,
                p,
            )
        })?;
        let mlp = path.push("mlp", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.mlp, &patch.mlp, op, p)
        })?;
        let post_feedforward_layernorm = path.push("post_feedforward_layernorm", |p| {
            Norm::zip::<Base, Patch, Out, O>(
                &base.post_feedforward_layernorm,
                &patch.post_feedforward_layernorm,
                op,
                p,
            )
        })?;
        let mlp_add = path.push("mlp_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.mlp_add, &patch.mlp_add, op, p)
        })?;
        Ok(transformer::SandwichNorm {
            input_layernorm,
            self_attn,
            post_attention_layernorm,
            attention_add,
            pre_feedforward_layernorm,
            mlp,
            post_feedforward_layernorm,
            mlp_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("input_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.input_layernorm,
                &patch.input_layernorm,
                op,
                p,
            )
        })?;
        path.push("self_attn", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.self_attn, &patch.self_attn, op, p)
        })?;
        path.push("post_attention_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.post_attention_layernorm,
                &patch.post_attention_layernorm,
                op,
                p,
            )
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("pre_feedforward_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.pre_feedforward_layernorm,
                &patch.pre_feedforward_layernorm,
                op,
                p,
            )
        })?;
        path.push("mlp", |p| {
            FeedForward::overwrite::<Target, Patch, O>(&mut target.mlp, &patch.mlp, op, p)
        })?;
        path.push("post_feedforward_layernorm", |p| {
            Norm::overwrite::<Target, Patch, O>(
                &mut target.post_feedforward_layernorm,
                &patch.post_feedforward_layernorm,
                op,
                p,
            )
        })?;
        path.push("mlp_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.mlp_add, &patch.mlp_add, op, p)
        })
    }
}

// transformer::PostNorm

impl<
    Attention: Footprint,
    FeedForward: Footprint,
    AttentionNorm: Footprint,
    FeedForwardNorm: Footprint,
    Add: Footprint,
> Footprint for transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    const SIZE: usize = Attention::SIZE
        + Add::SIZE
        + AttentionNorm::SIZE
        + FeedForward::SIZE
        + Add::SIZE
        + FeedForwardNorm::SIZE;
}

impl<Attention: Load, FeedForward: Load, AttentionNorm: Load, FeedForwardNorm: Load, Add: Load> Load
    for transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let attention = children.ask(l.field("attention", "", Attention::load))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let attention_norm =
                children.ask(l.field("attention_norm", "", AttentionNorm::load))?;
            let feedforward = children.ask(l.field("feedforward", "", FeedForward::load))?;
            let feedforward_add = children.ask(l.field("feedforward_add", "", Add::load))?;
            let feedforward_norm =
                children.ask(l.field("feedforward_norm", "", FeedForwardNorm::load))?;
            let node = match (
                attention,
                attention_add,
                attention_norm,
                feedforward,
                feedforward_add,
                feedforward_norm,
            ) {
                (
                    Some(attention),
                    Some(attention_add),
                    Some(attention_norm),
                    Some(feedforward),
                    Some(feedforward_add),
                    Some(feedforward_norm),
                ) => Some(Self {
                    attention,
                    attention_add,
                    attention_norm,
                    feedforward,
                    feedforward_add,
                    feedforward_norm,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    Attention: Transfer,
    FeedForward: Transfer,
    AttentionNorm: Transfer,
    FeedForwardNorm: Transfer,
    Add: Transfer,
> Transfer for transformer::PostNorm<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    type In<X: Memory> = transformer::PostNorm<
        Attention::In<X>,
        FeedForward::In<X>,
        AttentionNorm::In<X>,
        FeedForwardNorm::In<X>,
        Add::In<X>,
    >;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let attention = path.push("attention", |p| {
            Attention::map::<From, To, O>(&from.attention, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::map::<From, To, O>(&from.attention_norm, op, p)
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::map::<From, To, O>(&from.feedforward, op, p)
        })?;
        let feedforward_add = path.push("feedforward_add", |p| {
            Add::map::<From, To, O>(&from.feedforward_add, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::map::<From, To, O>(&from.feedforward_norm, op, p)
        })?;
        Ok(transformer::PostNorm {
            attention,
            attention_add,
            attention_norm,
            feedforward,
            feedforward_add,
            feedforward_norm,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let attention = path.push("attention", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.attention, &patch.attention, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::zip::<Base, Patch, Out, O>(
                &base.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.feedforward, &patch.feedforward, op, p)
        })?;
        let feedforward_add = path.push("feedforward_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.feedforward_add, &patch.feedforward_add, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::zip::<Base, Patch, Out, O>(
                &base.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        Ok(transformer::PostNorm {
            attention,
            attention_add,
            attention_norm,
            feedforward,
            feedforward_add,
            feedforward_norm,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("attention", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.attention, &patch.attention, op, p)
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("attention_norm", |p| {
            AttentionNorm::overwrite::<Target, Patch, O>(
                &mut target.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        path.push("feedforward", |p| {
            FeedForward::overwrite::<Target, Patch, O>(
                &mut target.feedforward,
                &patch.feedforward,
                op,
                p,
            )
        })?;
        path.push("feedforward_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.feedforward_add,
                &patch.feedforward_add,
                op,
                p,
            )
        })?;
        path.push("feedforward_norm", |p| {
            FeedForwardNorm::overwrite::<Target, Patch, O>(
                &mut target.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })
    }
}

// transformer::ParallelResidual

impl<
    Attention: Footprint,
    FeedForward: Footprint,
    AttentionNorm: Footprint,
    FeedForwardNorm: Footprint,
    Add: Footprint,
> Footprint
    for transformer::ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    const SIZE: usize = AttentionNorm::SIZE
        + Attention::SIZE
        + FeedForwardNorm::SIZE
        + FeedForward::SIZE
        + Add::SIZE
        + Add::SIZE;
}

impl<Attention: Load, FeedForward: Load, AttentionNorm: Load, FeedForwardNorm: Load, Add: Load> Load
    for transformer::ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let attention_norm =
                children.ask(l.field("attention_norm", "", AttentionNorm::load))?;
            let attention = children.ask(l.field("attention", "", Attention::load))?;
            let feedforward_norm =
                children.ask(l.field("feedforward_norm", "", FeedForwardNorm::load))?;
            let feedforward = children.ask(l.field("feedforward", "", FeedForward::load))?;
            let branch_add = children.ask(l.field("branch_add", "", Add::load))?;
            let residual_add = children.ask(l.field("residual_add", "", Add::load))?;
            let node = match (
                attention_norm,
                attention,
                feedforward_norm,
                feedforward,
                branch_add,
                residual_add,
            ) {
                (
                    Some(attention_norm),
                    Some(attention),
                    Some(feedforward_norm),
                    Some(feedforward),
                    Some(branch_add),
                    Some(residual_add),
                ) => Some(Self {
                    attention_norm,
                    attention,
                    feedforward_norm,
                    feedforward,
                    branch_add,
                    residual_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    Attention: Transfer,
    FeedForward: Transfer,
    AttentionNorm: Transfer,
    FeedForwardNorm: Transfer,
    Add: Transfer,
> Transfer
    for transformer::ParallelResidual<Attention, FeedForward, AttentionNorm, FeedForwardNorm, Add>
{
    type In<X: Memory> = transformer::ParallelResidual<
        Attention::In<X>,
        FeedForward::In<X>,
        AttentionNorm::In<X>,
        FeedForwardNorm::In<X>,
        Add::In<X>,
    >;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::map::<From, To, O>(&from.attention_norm, op, p)
        })?;
        let attention = path.push("attention", |p| {
            Attention::map::<From, To, O>(&from.attention, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::map::<From, To, O>(&from.feedforward_norm, op, p)
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::map::<From, To, O>(&from.feedforward, op, p)
        })?;
        let branch_add = path.push("branch_add", |p| {
            Add::map::<From, To, O>(&from.branch_add, op, p)
        })?;
        let residual_add = path.push("residual_add", |p| {
            Add::map::<From, To, O>(&from.residual_add, op, p)
        })?;
        Ok(transformer::ParallelResidual {
            attention_norm,
            attention,
            feedforward_norm,
            feedforward,
            branch_add,
            residual_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::zip::<Base, Patch, Out, O>(
                &base.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        let attention = path.push("attention", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.attention, &patch.attention, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::zip::<Base, Patch, Out, O>(
                &base.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.feedforward, &patch.feedforward, op, p)
        })?;
        let branch_add = path.push("branch_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.branch_add, &patch.branch_add, op, p)
        })?;
        let residual_add = path.push("residual_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.residual_add, &patch.residual_add, op, p)
        })?;
        Ok(transformer::ParallelResidual {
            attention_norm,
            attention,
            feedforward_norm,
            feedforward,
            branch_add,
            residual_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("attention_norm", |p| {
            AttentionNorm::overwrite::<Target, Patch, O>(
                &mut target.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        path.push("attention", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.attention, &patch.attention, op, p)
        })?;
        path.push("feedforward_norm", |p| {
            FeedForwardNorm::overwrite::<Target, Patch, O>(
                &mut target.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        path.push("feedforward", |p| {
            FeedForward::overwrite::<Target, Patch, O>(
                &mut target.feedforward,
                &patch.feedforward,
                op,
                p,
            )
        })?;
        path.push("branch_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.branch_add, &patch.branch_add, op, p)
        })?;
        path.push("residual_add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.residual_add, &patch.residual_add, op, p)
        })
    }
}

// transformer::Routed

impl<
    AttentionNorm: Footprint,
    Attention: Footprint,
    FeedForwardNorm: Footprint,
    FeedForward: Footprint,
    Add: Footprint,
> Footprint for transformer::Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add>
{
    const SIZE: usize = AttentionNorm::SIZE
        + Attention::SIZE
        + Add::SIZE
        + FeedForwardNorm::SIZE
        + FeedForward::SIZE
        + Add::SIZE;
}

impl<AttentionNorm: Load, Attention: Load, FeedForwardNorm: Load, FeedForward: Load, Add: Load> Load
    for transformer::Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let attention_norm =
                children.ask(l.field("attention_norm", "", AttentionNorm::load))?;
            let attention = children.ask(l.field("attention", "", Attention::load))?;
            let attention_add = children.ask(l.field("attention_add", "", Add::load))?;
            let feedforward_norm =
                children.ask(l.field("feedforward_norm", "", FeedForwardNorm::load))?;
            let feedforward = children.ask(l.field("feedforward", "", FeedForward::load))?;
            let feedforward_add = children.ask(l.field("feedforward_add", "", Add::load))?;
            let node = match (
                attention_norm,
                attention,
                attention_add,
                feedforward_norm,
                feedforward,
                feedforward_add,
            ) {
                (
                    Some(attention_norm),
                    Some(attention),
                    Some(attention_add),
                    Some(feedforward_norm),
                    Some(feedforward),
                    Some(feedforward_add),
                ) => Some(Self {
                    attention_norm,
                    attention,
                    attention_add,
                    feedforward_norm,
                    feedforward,
                    feedforward_add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    AttentionNorm: Transfer,
    Attention: Transfer,
    FeedForwardNorm: Transfer,
    FeedForward: Transfer,
    Add: Transfer,
> Transfer for transformer::Routed<AttentionNorm, Attention, FeedForwardNorm, FeedForward, Add>
{
    type In<X: Memory> = transformer::Routed<
        AttentionNorm::In<X>,
        Attention::In<X>,
        FeedForwardNorm::In<X>,
        FeedForward::In<X>,
        Add::In<X>,
    >;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::map::<From, To, O>(&from.attention_norm, op, p)
        })?;
        let attention = path.push("attention", |p| {
            Attention::map::<From, To, O>(&from.attention, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::map::<From, To, O>(&from.attention_add, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::map::<From, To, O>(&from.feedforward_norm, op, p)
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::map::<From, To, O>(&from.feedforward, op, p)
        })?;
        let feedforward_add = path.push("feedforward_add", |p| {
            Add::map::<From, To, O>(&from.feedforward_add, op, p)
        })?;
        Ok(transformer::Routed {
            attention_norm,
            attention,
            attention_add,
            feedforward_norm,
            feedforward,
            feedforward_add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let attention_norm = path.push("attention_norm", |p| {
            AttentionNorm::zip::<Base, Patch, Out, O>(
                &base.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        let attention = path.push("attention", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.attention, &patch.attention, op, p)
        })?;
        let attention_add = path.push("attention_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.attention_add, &patch.attention_add, op, p)
        })?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::zip::<Base, Patch, Out, O>(
                &base.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::zip::<Base, Patch, Out, O>(&base.feedforward, &patch.feedforward, op, p)
        })?;
        let feedforward_add = path.push("feedforward_add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.feedforward_add, &patch.feedforward_add, op, p)
        })?;
        Ok(transformer::Routed {
            attention_norm,
            attention,
            attention_add,
            feedforward_norm,
            feedforward,
            feedforward_add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("attention_norm", |p| {
            AttentionNorm::overwrite::<Target, Patch, O>(
                &mut target.attention_norm,
                &patch.attention_norm,
                op,
                p,
            )
        })?;
        path.push("attention", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.attention, &patch.attention, op, p)
        })?;
        path.push("attention_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.attention_add,
                &patch.attention_add,
                op,
                p,
            )
        })?;
        path.push("feedforward_norm", |p| {
            FeedForwardNorm::overwrite::<Target, Patch, O>(
                &mut target.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        path.push("feedforward", |p| {
            FeedForward::overwrite::<Target, Patch, O>(
                &mut target.feedforward,
                &patch.feedforward,
                op,
                p,
            )
        })?;
        path.push("feedforward_add", |p| {
            Add::overwrite::<Target, Patch, O>(
                &mut target.feedforward_add,
                &patch.feedforward_add,
                op,
                p,
            )
        })
    }
}

// transformer::Partition

impl<Split: Footprint, Left: Footprint, Right: Footprint, Merge: Footprint> Footprint
    for transformer::Partition<Split, Left, Right, Merge>
{
    const SIZE: usize = Split::SIZE + Left::SIZE + Right::SIZE + Merge::SIZE;
}

impl<Split: Load, Left: Load, Right: Load, Merge: Load> Load
    for transformer::Partition<Split, Left, Right, Merge>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let split = children.ask(l.field("split", "", Split::load))?;
            let left = children.ask(l.field("left", "", Left::load))?;
            let right = children.ask(l.field("right", "", Right::load))?;
            let merge = children.ask(l.field("merge", "", Merge::load))?;
            let node = match (split, left, right, merge) {
                (Some(split), Some(left), Some(right), Some(merge)) => Some(Self {
                    split,
                    left,
                    right,
                    merge,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Split: Transfer, Left: Transfer, Right: Transfer, Merge: Transfer> Transfer
    for transformer::Partition<Split, Left, Right, Merge>
{
    type In<X: Memory> =
        transformer::Partition<Split::In<X>, Left::In<X>, Right::In<X>, Merge::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let split = path.push("split", |p| Split::map::<From, To, O>(&from.split, op, p))?;
        let left = path.push("left", |p| Left::map::<From, To, O>(&from.left, op, p))?;
        let right = path.push("right", |p| Right::map::<From, To, O>(&from.right, op, p))?;
        let merge = path.push("merge", |p| Merge::map::<From, To, O>(&from.merge, op, p))?;
        Ok(transformer::Partition {
            split,
            left,
            right,
            merge,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let split = path.push("split", |p| {
            Split::zip::<Base, Patch, Out, O>(&base.split, &patch.split, op, p)
        })?;
        let left = path.push("left", |p| {
            Left::zip::<Base, Patch, Out, O>(&base.left, &patch.left, op, p)
        })?;
        let right = path.push("right", |p| {
            Right::zip::<Base, Patch, Out, O>(&base.right, &patch.right, op, p)
        })?;
        let merge = path.push("merge", |p| {
            Merge::zip::<Base, Patch, Out, O>(&base.merge, &patch.merge, op, p)
        })?;
        Ok(transformer::Partition {
            split,
            left,
            right,
            merge,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("split", |p| {
            Split::overwrite::<Target, Patch, O>(&mut target.split, &patch.split, op, p)
        })?;
        path.push("left", |p| {
            Left::overwrite::<Target, Patch, O>(&mut target.left, &patch.left, op, p)
        })?;
        path.push("right", |p| {
            Right::overwrite::<Target, Patch, O>(&mut target.right, &patch.right, op, p)
        })?;
        path.push("merge", |p| {
            Merge::overwrite::<Target, Patch, O>(&mut target.merge, &patch.merge, op, p)
        })
    }
}

// transformer::Unmasked

impl<Attention: Footprint> Footprint for transformer::Unmasked<Attention> {
    const SIZE: usize = Attention::SIZE;
}

impl<Attention: Load> Load for transformer::Unmasked<Attention> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Attention::load).map(Self))
    }
}

impl<Attention: Transfer> Transfer for transformer::Unmasked<Attention> {
    type In<X: Memory> = transformer::Unmasked<Attention::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| Attention::map::<From, To, O>(&from.0, op, p))
            .map(transformer::Unmasked)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            Attention::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(transformer::Unmasked)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Attention::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// residual::Residual

impl<Norm: Footprint, Branch: Footprint, Add: Footprint> Footprint
    for residual::Residual<Norm, Branch, Add>
{
    const SIZE: usize = Norm::SIZE + Branch::SIZE + Add::SIZE;
}

impl<Norm: Load, Branch: Load, Add: Load> Load for residual::Residual<Norm, Branch, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let norm = children.ask(l.field("0", "", Norm::load))?;
            let branch = children.ask(l.field("1", "", Branch::load))?;
            let add = children.ask(l.field("2", "", Add::load))?;
            let node = match (norm, branch, add) {
                (Some(norm), Some(branch), Some(add)) => Some(Self(norm, branch, add)),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Norm: Transfer, Branch: Transfer, Add: Transfer> Transfer
    for residual::Residual<Norm, Branch, Add>
{
    type In<X: Memory> = residual::Residual<Norm::In<X>, Branch::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let norm = path.push("0", |p| Norm::map::<From, To, O>(&from.0, op, p))?;
        let branch = path.push("1", |p| Branch::map::<From, To, O>(&from.1, op, p))?;
        let add = path.push("2", |p| Add::map::<From, To, O>(&from.2, op, p))?;
        Ok(residual::Residual(norm, branch, add))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let norm = path.push("0", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let branch = path.push("1", |p| {
            Branch::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        let add = path.push("2", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.2, &patch.2, op, p)
        })?;
        Ok(residual::Residual(norm, branch, add))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            Branch::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })?;
        path.push("2", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.2, &patch.2, op, p)
        })
    }
}

// residual::Unnormed

impl<Branch: Footprint, Add: Footprint> Footprint for residual::Unnormed<Branch, Add> {
    const SIZE: usize = Branch::SIZE + Add::SIZE;
}

impl<Branch: Load, Add: Load> Load for residual::Unnormed<Branch, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let branch = children.ask(l.field("0", "", Branch::load))?;
            let add = children.ask(l.field("1", "", Add::load))?;
            children
                .node(branch.zip(add))
                .map(|(branch, add)| Self(branch, add))
        })
    }
}

impl<Branch: Transfer, Add: Transfer> Transfer for residual::Unnormed<Branch, Add> {
    type In<X: Memory> = residual::Unnormed<Branch::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let branch = path.push("0", |p| Branch::map::<From, To, O>(&from.0, op, p))?;
        let add = path.push("1", |p| Add::map::<From, To, O>(&from.1, op, p))?;
        Ok(residual::Unnormed(branch, add))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let branch = path.push("0", |p| {
            Branch::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let add = path.push("1", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(residual::Unnormed(branch, add))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Branch::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

// residual::Sum

impl<Parts: Footprint, Merge: Footprint> Footprint for residual::Sum<Parts, Merge> {
    const SIZE: usize = Parts::SIZE + Merge::SIZE;
}

impl<Parts: Load, Merge: Load> Load for residual::Sum<Parts, Merge> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let parts = children.ask(l.field("0", "", Parts::load))?;
            let merge = children.ask(l.field("1", "", Merge::load))?;
            children
                .node(parts.zip(merge))
                .map(|(parts, merge)| Self(parts, merge))
        })
    }
}

impl<Parts: Transfer, Merge: Transfer> Transfer for residual::Sum<Parts, Merge> {
    type In<X: Memory> = residual::Sum<Parts::In<X>, Merge::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let parts = path.push("0", |p| Parts::map::<From, To, O>(&from.0, op, p))?;
        let merge = path.push("1", |p| Merge::map::<From, To, O>(&from.1, op, p))?;
        Ok(residual::Sum(parts, merge))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let parts = path.push("0", |p| {
            Parts::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let merge = path.push("1", |p| {
            Merge::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(residual::Sum(parts, merge))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Parts::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            Merge::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

// residual::Shortcut

impl<Project: Footprint, Add: Footprint> Footprint for residual::Shortcut<Project, Add> {
    const SIZE: usize = Project::SIZE + Add::SIZE;
}

impl<Project: Load, Add: Load> Load for residual::Shortcut<Project, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let project = children.ask(l.field("0", "", Project::load))?;
            let add = children.ask(l.field("1", "", Add::load))?;
            children
                .node(project.zip(add))
                .map(|(project, add)| Self(project, add))
        })
    }
}

impl<Project: Transfer, Add: Transfer> Transfer for residual::Shortcut<Project, Add> {
    type In<X: Memory> = residual::Shortcut<Project::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let project = path.push("0", |p| Project::map::<From, To, O>(&from.0, op, p))?;
        let add = path.push("1", |p| Add::map::<From, To, O>(&from.1, op, p))?;
        Ok(residual::Shortcut(project, add))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let project = path.push("0", |p| {
            Project::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let add = path.push("1", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(residual::Shortcut(project, add))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Project::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

// residual::Gated

impl<Weight: Footprint, Activation: Footprint, Mask: Footprint, Add: Footprint> Footprint
    for residual::Gated<Weight, Activation, Mask, Add>
{
    const SIZE: usize = Weight::SIZE + Activation::SIZE + Mask::SIZE + Add::SIZE;
}

impl<Weight: Load, Activation: Load, Mask: Load, Add: Load> Load
    for residual::Gated<Weight, Activation, Mask, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let gate = children.ask(l.field("gate", "", Weight::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let mask = children.ask(l.field("mask", "", Mask::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (gate, activation, mask, add) {
                (Some(gate), Some(activation), Some(mask), Some(add)) => Some(Self {
                    gate,
                    activation,
                    mask,
                    add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Weight: Transfer, Activation: Transfer, Mask: Transfer, Add: Transfer> Transfer
    for residual::Gated<Weight, Activation, Mask, Add>
{
    type In<X: Memory> = residual::Gated<Weight::In<X>, Activation::In<X>, Mask::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let gate = path.push("gate", |p| Weight::map::<From, To, O>(&from.gate, op, p))?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let mask = path.push("mask", |p| Mask::map::<From, To, O>(&from.mask, op, p))?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(residual::Gated {
            gate,
            activation,
            mask,
            add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let gate = path.push("gate", |p| {
            Weight::zip::<Base, Patch, Out, O>(&base.gate, &patch.gate, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let mask = path.push("mask", |p| {
            Mask::zip::<Base, Patch, Out, O>(&base.mask, &patch.mask, op, p)
        })?;
        let add = path.push("add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.add, &patch.add, op, p)
        })?;
        Ok(residual::Gated {
            gate,
            activation,
            mask,
            add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("gate", |p| {
            Weight::overwrite::<Target, Patch, O>(&mut target.gate, &patch.gate, op, p)
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("mask", |p| {
            Mask::overwrite::<Target, Patch, O>(&mut target.mask, &patch.mask, op, p)
        })?;
        path.push("add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}

// residual::Scaled

impl<Weight: Footprint, Activation: Footprint, Add: Footprint> Footprint
    for residual::Scaled<Weight, Activation, Add>
{
    const SIZE: usize = Weight::SIZE + Activation::SIZE + Add::SIZE;
}

impl<Weight: Load, Activation: Load, Add: Load> Load for residual::Scaled<Weight, Activation, Add> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let weight = children.ask(l.field("weight", "", Weight::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (weight, activation, add) {
                (Some(weight), Some(activation), Some(add)) => Some(Self {
                    weight,
                    activation,
                    add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Weight: Transfer, Activation: Transfer, Add: Transfer> Transfer
    for residual::Scaled<Weight, Activation, Add>
{
    type In<X: Memory> = residual::Scaled<Weight::In<X>, Activation::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::map::<From, To, O>(&from.weight, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(residual::Scaled {
            weight,
            activation,
            add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let weight = path.push("weight", |p| {
            Weight::zip::<Base, Patch, Out, O>(&base.weight, &patch.weight, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let add = path.push("add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.add, &patch.add, op, p)
        })?;
        Ok(residual::Scaled {
            weight,
            activation,
            add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("weight", |p| {
            Weight::overwrite::<Target, Patch, O>(&mut target.weight, &patch.weight, op, p)
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}

// generic::Layers

impl<C: Footprint, K: Footprint> Footprint for generic::Layers<C, K> {
    const SIZE: usize = C::SIZE + K::SIZE;
}

impl<C: Load, K: Load> Load for generic::Layers<C, K> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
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

impl<C: Transfer, K: Transfer> Transfer for generic::Layers<C, K> {
    type In<X: Memory> = generic::Layers<C::In<X>, K::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let layers = path.push("layers", |p| C::map::<From, To, O>(&from.layers, op, p))?;
        let kind = path.push("kind", |p| K::map::<From, To, O>(&from.kind, op, p))?;
        Ok(generic::Layers { layers, kind })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let layers = path.push("layers", |p| {
            C::zip::<Base, Patch, Out, O>(&base.layers, &patch.layers, op, p)
        })?;
        let kind = path.push("kind", |p| {
            K::zip::<Base, Patch, Out, O>(&base.kind, &patch.kind, op, p)
        })?;
        Ok(generic::Layers { layers, kind })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("layers", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.layers, &patch.layers, op, p)
        })?;
        path.push("kind", |p| {
            K::overwrite::<Target, Patch, O>(&mut target.kind, &patch.kind, op, p)
        })
    }
}

// generic::Rolled

impl Footprint for generic::Rolled {
    const SIZE: usize = 0;
}

impl Load for generic::Rolled {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for generic::Rolled {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// generic::Unrolled

impl Footprint for generic::Unrolled {
    const SIZE: usize = 0;
}

impl Load for generic::Unrolled {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for generic::Unrolled {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        _: &'a Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// generic::Interleave

impl<C: Footprint, const ORDER: &'static [generic::Branch]> Footprint
    for generic::Interleave<C, ORDER>
{
    const SIZE: usize = C::SIZE;
}

impl<C: Load, const ORDER: &'static [generic::Branch]> Load for generic::Interleave<C, ORDER> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("layers", "", C::load).map(|layers| Self { layers }))
    }
}

impl<C: Transfer, const ORDER: &'static [generic::Branch]> Transfer
    for generic::Interleave<C, ORDER>
{
    type In<X: Memory> = generic::Interleave<C::In<X>, ORDER>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let layers = path.push("layers", |p| C::map::<From, To, O>(&from.layers, op, p))?;
        Ok(generic::Interleave { layers })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let layers = path.push("layers", |p| {
            C::zip::<Base, Patch, Out, O>(&base.layers, &patch.layers, op, p)
        })?;
        Ok(generic::Interleave { layers })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("layers", |p| {
            C::overwrite::<Target, Patch, O>(&mut target.layers, &patch.layers, op, p)
        })
    }
}

// language::Backbone

impl<Embedding: Footprint, Body: Footprint> Footprint for language::Backbone<Embedding, Body> {
    const SIZE: usize = Embedding::SIZE + Body::SIZE;
}

impl<Embedding: Load, Body: Load> Load for language::Backbone<Embedding, Body> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embedding = children.ask(l.field("embedding", "", Embedding::load))?;
            let body = children.ask(l.field("body", "layers", Body::load))?;
            children
                .node(embedding.zip(body))
                .map(|(embedding, body)| Self { embedding, body })
        })
    }
}

impl<Embedding: Transfer, Body: Transfer> Transfer for language::Backbone<Embedding, Body> {
    type In<X: Memory> = language::Backbone<Embedding::In<X>, Body::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::map::<From, To, O>(&from.embedding, op, p)
        })?;
        let body = path.push("body", |p| Body::map::<From, To, O>(&from.body, op, p))?;
        Ok(language::Backbone { embedding, body })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::zip::<Base, Patch, Out, O>(&base.embedding, &patch.embedding, op, p)
        })?;
        let body = path.push("body", |p| {
            Body::zip::<Base, Patch, Out, O>(&base.body, &patch.body, op, p)
        })?;
        Ok(language::Backbone { embedding, body })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embedding", |p| {
            Embedding::overwrite::<Target, Patch, O>(&mut target.embedding, &patch.embedding, op, p)
        })?;
        path.push("body", |p| {
            Body::overwrite::<Target, Patch, O>(&mut target.body, &patch.body, op, p)
        })
    }
}

// language::Normalized

impl<Body: Footprint, Norm: Footprint> Footprint for language::Normalized<Body, Norm> {
    const SIZE: usize = Body::SIZE + Norm::SIZE;
}

impl<Body: Load, Norm: Load> Load for language::Normalized<Body, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let body = children.ask(l.field("body", "", Body::load))?;
            let norm = children.ask(l.field("norm", "norm", Norm::load))?;
            children
                .node(body.zip(norm))
                .map(|(body, norm)| Self { body, norm })
        })
    }
}

impl<Body: Transfer, Norm: Transfer> Transfer for language::Normalized<Body, Norm> {
    type In<X: Memory> = language::Normalized<Body::In<X>, Norm::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let body = path.push("body", |p| Body::map::<From, To, O>(&from.body, op, p))?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        Ok(language::Normalized { body, norm })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let body = path.push("body", |p| {
            Body::zip::<Base, Patch, Out, O>(&base.body, &patch.body, op, p)
        })?;
        let norm = path.push("norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm, &patch.norm, op, p)
        })?;
        Ok(language::Normalized { body, norm })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("body", |p| {
            Body::overwrite::<Target, Patch, O>(&mut target.body, &patch.body, op, p)
        })?;
        path.push("norm", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })
    }
}

// language::Readout

impl<Body: Footprint, Head: Footprint> Footprint for language::Readout<Body, Head> {
    const SIZE: usize = Body::SIZE + Head::SIZE;
}

impl<Body: Load, Head: Load> Load for language::Readout<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let body = children.ask(l.field("0", "", Body::load))?;
            let head = children.ask(l.field("1", "", Head::load))?;
            children
                .node(body.zip(head))
                .map(|(body, head)| Self(body, head))
        })
    }
}

impl<Body: Transfer, Head: Transfer> Transfer for language::Readout<Body, Head> {
    type In<X: Memory> = language::Readout<Body::In<X>, Head::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let body = path.push("0", |p| Body::map::<From, To, O>(&from.0, op, p))?;
        let head = path.push("1", |p| Head::map::<From, To, O>(&from.1, op, p))?;
        Ok(language::Readout(body, head))
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let body = path.push("0", |p| {
            Body::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })?;
        let head = path.push("1", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.1, &patch.1, op, p)
        })?;
        Ok(language::Readout(body, head))
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Body::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })?;
        path.push("1", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.1, &patch.1, op, p)
        })
    }
}

// language::FeatureHead

impl<Body: Footprint, Head: Footprint> Footprint for language::FeatureHead<Body, Head> {
    const SIZE: usize = Body::SIZE + Head::SIZE;
}

impl<Body: Load, Head: Load> Load for language::FeatureHead<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let body = children.ask(l.field("body", "", Body::load))?;
            let head = children.ask(l.field("head", "", Head::load))?;
            children
                .node(body.zip(head))
                .map(|(body, head)| Self { body, head })
        })
    }
}

impl<Body: Transfer, Head: Transfer> Transfer for language::FeatureHead<Body, Head> {
    type In<X: Memory> = language::FeatureHead<Body::In<X>, Head::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let body = path.push("body", |p| Body::map::<From, To, O>(&from.body, op, p))?;
        let head = path.push("head", |p| Head::map::<From, To, O>(&from.head, op, p))?;
        Ok(language::FeatureHead { body, head })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let body = path.push("body", |p| {
            Body::zip::<Base, Patch, Out, O>(&base.body, &patch.body, op, p)
        })?;
        let head = path.push("head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.head, &patch.head, op, p)
        })?;
        Ok(language::FeatureHead { body, head })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("body", |p| {
            Body::overwrite::<Target, Patch, O>(&mut target.body, &patch.body, op, p)
        })?;
        path.push("head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.head, &patch.head, op, p)
        })
    }
}

// language::Pooler

impl<Body: Footprint, Head: Footprint> Footprint for language::Pooler<Body, Head> {
    const SIZE: usize = Body::SIZE + Head::SIZE;
}

impl<Body: Load, Head: Load> Load for language::Pooler<Body, Head> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let body = children.ask(l.field("body", "", Body::load))?;
            let head = children.ask(l.field("head", "", Head::load))?;
            children
                .node(body.zip(head))
                .map(|(body, head)| Self { body, head })
        })
    }
}

impl<Body: Transfer, Head: Transfer> Transfer for language::Pooler<Body, Head> {
    type In<X: Memory> = language::Pooler<Body::In<X>, Head::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let body = path.push("body", |p| Body::map::<From, To, O>(&from.body, op, p))?;
        let head = path.push("head", |p| Head::map::<From, To, O>(&from.head, op, p))?;
        Ok(language::Pooler { body, head })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let body = path.push("body", |p| {
            Body::zip::<Base, Patch, Out, O>(&base.body, &patch.body, op, p)
        })?;
        let head = path.push("head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.head, &patch.head, op, p)
        })?;
        Ok(language::Pooler { body, head })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("body", |p| {
            Body::overwrite::<Target, Patch, O>(&mut target.body, &patch.body, op, p)
        })?;
        path.push("head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.head, &patch.head, op, p)
        })
    }
}

// language::SequenceHead

impl<Pool: Footprint, Score: Footprint> Footprint for language::SequenceHead<Pool, Score> {
    const SIZE: usize = Pool::SIZE + Score::SIZE;
}

impl<Pool: Load, Score: Load> Load for language::SequenceHead<Pool, Score> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let pool = children.ask(l.field("pool", "", Pool::load))?;
            let score = children.ask(l.field("score", "", Score::load))?;
            children
                .node(pool.zip(score))
                .map(|(pool, score)| Self { pool, score })
        })
    }
}

impl<Pool: Transfer, Score: Transfer> Transfer for language::SequenceHead<Pool, Score> {
    type In<X: Memory> = language::SequenceHead<Pool::In<X>, Score::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let pool = path.push("pool", |p| Pool::map::<From, To, O>(&from.pool, op, p))?;
        let score = path.push("score", |p| Score::map::<From, To, O>(&from.score, op, p))?;
        Ok(language::SequenceHead { pool, score })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let pool = path.push("pool", |p| {
            Pool::zip::<Base, Patch, Out, O>(&base.pool, &patch.pool, op, p)
        })?;
        let score = path.push("score", |p| {
            Score::zip::<Base, Patch, Out, O>(&base.score, &patch.score, op, p)
        })?;
        Ok(language::SequenceHead { pool, score })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("pool", |p| {
            Pool::overwrite::<Target, Patch, O>(&mut target.pool, &patch.pool, op, p)
        })?;
        path.push("score", |p| {
            Score::overwrite::<Target, Patch, O>(&mut target.score, &patch.score, op, p)
        })
    }
}

// language::MaskedHead

impl<Projection: Footprint, Activation: Footprint, Norm: Footprint, Head: Footprint> Footprint
    for language::MaskedHead<Projection, Activation, Norm, Head>
{
    const SIZE: usize = Projection::SIZE + Activation::SIZE + Norm::SIZE + Head::SIZE;
}

impl<Projection: Load, Activation: Load, Norm: Load, Head: Load> Load
    for language::MaskedHead<Projection, Activation, Norm, Head>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let projection = children.ask(l.field("projection", "", Projection::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let head = children.ask(l.field("head", "", Head::load))?;
            let node = match (projection, activation, norm, head) {
                (Some(projection), Some(activation), Some(norm), Some(head)) => Some(Self {
                    projection,
                    activation,
                    norm,
                    head,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Projection: Transfer, Activation: Transfer, Norm: Transfer, Head: Transfer> Transfer
    for language::MaskedHead<Projection, Activation, Norm, Head>
{
    type In<X: Memory> =
        language::MaskedHead<Projection::In<X>, Activation::In<X>, Norm::In<X>, Head::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::map::<From, To, O>(&from.projection, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let head = path.push("head", |p| Head::map::<From, To, O>(&from.head, op, p))?;
        Ok(language::MaskedHead {
            projection,
            activation,
            norm,
            head,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::zip::<Base, Patch, Out, O>(&base.projection, &patch.projection, op, p)
        })?;
        let activation = path.push("activation", |p| {
            Activation::zip::<Base, Patch, Out, O>(&base.activation, &patch.activation, op, p)
        })?;
        let norm = path.push("norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm, &patch.norm, op, p)
        })?;
        let head = path.push("head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.head, &patch.head, op, p)
        })?;
        Ok(language::MaskedHead {
            projection,
            activation,
            norm,
            head,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("projection", |p| {
            Projection::overwrite::<Target, Patch, O>(
                &mut target.projection,
                &patch.projection,
                op,
                p,
            )
        })?;
        path.push("activation", |p| {
            Activation::overwrite::<Target, Patch, O>(
                &mut target.activation,
                &patch.activation,
                op,
                p,
            )
        })?;
        path.push("norm", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.head, &patch.head, op, p)
        })
    }
}

// language::ConditionedEmbedding

impl<Embedding: Footprint, Condition: Footprint, Add: Footprint> Footprint
    for language::ConditionedEmbedding<Embedding, Condition, Add>
{
    const SIZE: usize = Embedding::SIZE + Condition::SIZE + Add::SIZE;
}

impl<Embedding: Load, Condition: Load, Add: Load> Load
    for language::ConditionedEmbedding<Embedding, Condition, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let embedding = children.ask(l.field("embedding", "", Embedding::load))?;
            let condition = children.ask(l.field("condition", "", Condition::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (embedding, condition, add) {
                (Some(embedding), Some(condition), Some(add)) => Some(Self {
                    embedding,
                    condition,
                    add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Embedding: Transfer, Condition: Transfer, Add: Transfer> Transfer
    for language::ConditionedEmbedding<Embedding, Condition, Add>
{
    type In<X: Memory> =
        language::ConditionedEmbedding<Embedding::In<X>, Condition::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::map::<From, To, O>(&from.embedding, op, p)
        })?;
        let condition = path.push("condition", |p| {
            Condition::map::<From, To, O>(&from.condition, op, p)
        })?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(language::ConditionedEmbedding {
            embedding,
            condition,
            add,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let embedding = path.push("embedding", |p| {
            Embedding::zip::<Base, Patch, Out, O>(&base.embedding, &patch.embedding, op, p)
        })?;
        let condition = path.push("condition", |p| {
            Condition::zip::<Base, Patch, Out, O>(&base.condition, &patch.condition, op, p)
        })?;
        let add = path.push("add", |p| {
            Add::zip::<Base, Patch, Out, O>(&base.add, &patch.add, op, p)
        })?;
        Ok(language::ConditionedEmbedding {
            embedding,
            condition,
            add,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("embedding", |p| {
            Embedding::overwrite::<Target, Patch, O>(&mut target.embedding, &patch.embedding, op, p)
        })?;
        path.push("condition", |p| {
            Condition::overwrite::<Target, Patch, O>(&mut target.condition, &patch.condition, op, p)
        })?;
        path.push("add", |p| {
            Add::overwrite::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}
