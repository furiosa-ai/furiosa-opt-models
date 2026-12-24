//! Stage-1 [`Load`] and Stage-2 [`Transfer`] implementations for diffusion,
//! tensor-parallel, and convolution modules.

use furiosa_opt_kernels::tensor::memory::Memory;
use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::modules::convolution::{
    AntiAliased, Branch, ConvNext, Normalized, Scale, Stack, Stage,
};
use furiosa_opt_kernels::modules::diffusion::{Adaptive, DropExtra, Head, PairedHead};
use furiosa_opt_kernels::modules::parallel::{Exchanged, Gathered, RowParallel};
use furiosa_opt_kernels::ops::convolution::Convolution;
use furiosa_opt_kernels::ops::convolution::activation::Snake;
use furiosa_opt_kernels::ops::convolution::transpose::ConvolutionTranspose;
use furiosa_opt_kernels::tensor::parallel::Parallelism as Placement;
use furiosa_opt_std::prelude::{AxisName, M, bf16};

use super::super::{RawReader, Target, load_raw_pair};
use crate::checkpoint::{Children, LeafOp, Load, LoadError, Loader, PatchOp, Path, Transfer};

// Adaptive

impl<
    Modulation: Load,
    Attention: Load,
    FeedForward: Load,
    Norm: Load,
    Gate: Load,
    FeedForwardNorm: Load,
> Load for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let modulation = children.ask(l.field("modulation", "", Modulation::load))?;
            let attention = children.ask(l.field("attention", "", Attention::load))?;
            let feedforward = children.ask(l.field("feedforward", "", FeedForward::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let feedforward_norm =
                children.ask(l.field("feedforward_norm", "", FeedForwardNorm::load))?;
            let gate = children.ask(l.field("gate", "", Gate::load))?;
            let node = match (
                modulation,
                attention,
                feedforward,
                norm,
                feedforward_norm,
                gate,
            ) {
                (
                    Some(modulation),
                    Some(attention),
                    Some(feedforward),
                    Some(norm),
                    Some(feedforward_norm),
                    Some(gate),
                ) => Some(Self {
                    modulation,
                    attention,
                    feedforward,
                    norm,
                    feedforward_norm,
                    gate,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<
    Modulation: Transfer,
    Attention: Transfer,
    FeedForward: Transfer,
    Norm: Transfer,
    Gate: Transfer,
    FeedForwardNorm: Transfer,
> Transfer for Adaptive<Modulation, Attention, FeedForward, Norm, Gate, FeedForwardNorm>
{
    type In<X: Memory> = Adaptive<
        Modulation::In<X>,
        Attention::In<X>,
        FeedForward::In<X>,
        Norm::In<X>,
        Gate::In<X>,
        FeedForwardNorm::In<X>,
    >;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let modulation = path.push("modulation", |p| {
            Modulation::map::<From, To, O>(&from.modulation, op, p)
        })?;
        let attention = path.push("attention", |p| {
            Attention::map::<From, To, O>(&from.attention, op, p)
        })?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::map::<From, To, O>(&from.feedforward, op, p)
        })?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let feedforward_norm = path.push("feedforward_norm", |p| {
            FeedForwardNorm::map::<From, To, O>(&from.feedforward_norm, op, p)
        })?;
        let gate = path.push("gate", |p| Gate::map::<From, To, O>(&from.gate, op, p))?;
        Ok(Adaptive {
            modulation,
            attention,
            feedforward,
            norm,
            feedforward_norm,
            gate,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("modulation", |p| {
            Modulation::patch::<Target, Patch, O>(&mut target.modulation, &patch.modulation, op, p)
        })?;
        path.push("attention", |p| {
            Attention::patch::<Target, Patch, O>(&mut target.attention, &patch.attention, op, p)
        })?;
        path.push("feedforward", |p| {
            FeedForward::patch::<Target, Patch, O>(
                &mut target.feedforward,
                &patch.feedforward,
                op,
                p,
            )
        })?;
        path.push("norm", |p| {
            Norm::patch::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("feedforward_norm", |p| {
            FeedForwardNorm::patch::<Target, Patch, O>(
                &mut target.feedforward_norm,
                &patch.feedforward_norm,
                op,
                p,
            )
        })?;
        path.push("gate", |p| {
            Gate::patch::<Target, Patch, O>(&mut target.gate, &patch.gate, op, p)
        })
    }
}

// Head

impl<Modulation: Load, Norm: Load, Projection: Load> Load for Head<Modulation, Norm, Projection> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let modulation = children.ask(l.field("modulation", "", Modulation::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let projection = children.ask(l.field("projection", "", Projection::load))?;
            let node = match (modulation, norm, projection) {
                (Some(modulation), Some(norm), Some(projection)) => Some(Self {
                    modulation,
                    norm,
                    projection,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Modulation: Transfer, Norm: Transfer, Projection: Transfer> Transfer
    for Head<Modulation, Norm, Projection>
{
    type In<X: Memory> = Head<Modulation::In<X>, Norm::In<X>, Projection::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let modulation = path.push("modulation", |p| {
            Modulation::map::<From, To, O>(&from.modulation, op, p)
        })?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let projection = path.push("projection", |p| {
            Projection::map::<From, To, O>(&from.projection, op, p)
        })?;
        Ok(Head {
            modulation,
            norm,
            projection,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("modulation", |p| {
            Modulation::patch::<Target, Patch, O>(&mut target.modulation, &patch.modulation, op, p)
        })?;
        path.push("norm", |p| {
            Norm::patch::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("projection", |p| {
            Projection::patch::<Target, Patch, O>(&mut target.projection, &patch.projection, op, p)
        })
    }
}

// PairedHead

impl<Video: Load, Audio: Load> Load for PairedHead<Video, Audio> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let video = children.ask(l.field("video", "", Video::load))?;
            let audio = children.ask(l.field("audio", "", Audio::load))?;
            children
                .node(video.zip(audio))
                .map(|(video, audio)| Self { video, audio })
        })
    }
}

impl<Video: Transfer, Audio: Transfer> Transfer for PairedHead<Video, Audio> {
    type In<X: Memory> = PairedHead<Video::In<X>, Audio::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let video = path.push("video", |p| Video::map::<From, To, O>(&from.video, op, p))?;
        let audio = path.push("audio", |p| Audio::map::<From, To, O>(&from.audio, op, p))?;
        Ok(PairedHead { video, audio })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("video", |p| {
            Video::patch::<Target, Patch, O>(&mut target.video, &patch.video, op, p)
        })?;
        path.push("audio", |p| {
            Audio::patch::<Target, Patch, O>(&mut target.audio, &patch.audio, op, p)
        })
    }
}

// DropExtra

impl Load for DropExtra {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| Ok(Self))
    }
}

impl Transfer for DropExtra {
    type In<X: Memory> = Self;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<Self, LoadError> {
        Ok(Self)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        _: &mut Self,
        _: &'a Self,
        _: &mut O,
        _: &mut Path,
    ) -> Result<(), LoadError> {
        Ok(())
    }
}

// RowParallel

impl<L: Load, P: Placement> Load for RowParallel<L, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("operation", "", L::load).map(Self::new))
    }
}

impl<L: Transfer, P: Placement> Transfer for RowParallel<L, P> {
    type In<X: Memory> = RowParallel<L::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("operation", |p| {
            L::map::<From, To, O>(&from.operation, op, p)
        })
        .map(RowParallel::new)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("operation", |p| {
            L::patch::<Target, Patch, O>(&mut target.operation, &patch.operation, op, p)
        })
    }
}

// Gathered

impl<L: Load, P: Placement, Strategy> Load for Gathered<L, P, Strategy> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("operation", "", L::load).map(Self::new))
    }
}

impl<L: Transfer, P: Placement, Strategy> Transfer for Gathered<L, P, Strategy> {
    type In<X: Memory> = Gathered<L::In<X>, P, Strategy>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("operation", |p| {
            L::map::<From, To, O>(&from.operation, op, p)
        })
        .map(Gathered::new)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("operation", |p| {
            L::patch::<Target, Patch, O>(&mut target.operation, &patch.operation, op, p)
        })
    }
}

// Exchanged

impl<L: Load, P: Placement> Load for Exchanged<L, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("operation", "", L::load).map(Self::new))
    }
}

impl<L: Transfer, P: Placement> Transfer for Exchanged<L, P> {
    type In<X: Memory> = Exchanged<L::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("operation", |p| {
            L::map::<From, To, O>(&from.operation, op, p)
        })
        .map(Exchanged::new)
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("operation", |p| {
            L::patch::<Target, Patch, O>(&mut target.operation, &patch.operation, op, p)
        })
    }
}

// Normalized

impl<Norm: Load, Activation: Load, Conv: Load> Load for Normalized<Norm, Activation, Conv> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let convolution = children.ask(l.field("convolution", "", Conv::load))?;
            let node = match (norm, activation, convolution) {
                (Some(norm), Some(activation), Some(convolution)) => Some(Self {
                    norm,
                    activation,
                    convolution,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Norm: Transfer, Activation: Transfer, Conv: Transfer> Transfer
    for Normalized<Norm, Activation, Conv>
{
    type In<X: Memory> = Normalized<Norm::In<X>, Activation::In<X>, Conv::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let convolution = path.push("convolution", |p| {
            Conv::map::<From, To, O>(&from.convolution, op, p)
        })?;
        Ok(Normalized {
            norm,
            activation,
            convolution,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("norm", |p| {
            Norm::patch::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("activation", |p| {
            Activation::patch::<Target, Patch, O>(&mut target.activation, &patch.activation, op, p)
        })?;
        path.push("convolution", |p| {
            Conv::patch::<Target, Patch, O>(&mut target.convolution, &patch.convolution, op, p)
        })
    }
}

// Branch

impl<First: Load, Norm: Load, Activation: Load, Second: Load> Load
    for Branch<First, Norm, Activation, Second>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "", First::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let activation = children.ask(l.field("activation", "", Activation::load))?;
            let second = children.ask(l.field("second", "", Second::load))?;
            let node = match (first, norm, activation, second) {
                (Some(first), Some(norm), Some(activation), Some(second)) => Some(Self {
                    first,
                    norm,
                    activation,
                    second,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<First: Transfer, Norm: Transfer, Activation: Transfer, Second: Transfer> Transfer
    for Branch<First, Norm, Activation, Second>
{
    type In<X: Memory> = Branch<First::In<X>, Norm::In<X>, Activation::In<X>, Second::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let first = path.push("first", |p| First::map::<From, To, O>(&from.first, op, p))?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let activation = path.push("activation", |p| {
            Activation::map::<From, To, O>(&from.activation, op, p)
        })?;
        let second = path.push("second", |p| {
            Second::map::<From, To, O>(&from.second, op, p)
        })?;
        Ok(Branch {
            first,
            norm,
            activation,
            second,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("first", |p| {
            First::patch::<Target, Patch, O>(&mut target.first, &patch.first, op, p)
        })?;
        path.push("norm", |p| {
            Norm::patch::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("activation", |p| {
            Activation::patch::<Target, Patch, O>(&mut target.activation, &patch.activation, op, p)
        })?;
        path.push("second", |p| {
            Second::patch::<Target, Patch, O>(&mut target.second, &patch.second, op, p)
        })
    }
}

// Scale

impl<Downsample: Load, Inner: Load, Upsample: Load> Load for Scale<Downsample, Inner, Upsample> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let downsample = children.ask(l.field("downsample", "", Downsample::load))?;
            let inner = children.ask(l.field("inner", "", Inner::load))?;
            let upsample = children.ask(l.field("upsample", "", Upsample::load))?;
            let node = match (downsample, inner, upsample) {
                (Some(downsample), Some(inner), Some(upsample)) => Some(Self {
                    downsample,
                    inner,
                    upsample,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Downsample: Transfer, Inner: Transfer, Upsample: Transfer> Transfer
    for Scale<Downsample, Inner, Upsample>
{
    type In<X: Memory> = Scale<Downsample::In<X>, Inner::In<X>, Upsample::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let downsample = path.push("downsample", |p| {
            Downsample::map::<From, To, O>(&from.downsample, op, p)
        })?;
        let inner = path.push("inner", |p| Inner::map::<From, To, O>(&from.inner, op, p))?;
        let upsample = path.push("upsample", |p| {
            Upsample::map::<From, To, O>(&from.upsample, op, p)
        })?;
        Ok(Scale {
            downsample,
            inner,
            upsample,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("downsample", |p| {
            Downsample::patch::<Target, Patch, O>(&mut target.downsample, &patch.downsample, op, p)
        })?;
        path.push("inner", |p| {
            Inner::patch::<Target, Patch, O>(&mut target.inner, &patch.inner, op, p)
        })?;
        path.push("upsample", |p| {
            Upsample::patch::<Target, Patch, O>(&mut target.upsample, &patch.upsample, op, p)
        })
    }
}

// Stage

impl<Layers: Load, Resample: Load> Load for Stage<Layers, Resample> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let layers = children.ask(l.field("layers", "", Layers::load))?;
            let resample = children.ask(l.field("resample", "", Resample::load))?;
            children
                .node(layers.zip(resample))
                .map(|(layers, resample)| Self { layers, resample })
        })
    }
}

impl<Layers: Transfer, Resample: Transfer> Transfer for Stage<Layers, Resample> {
    type In<X: Memory> = Stage<Layers::In<X>, Resample::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let layers = path.push("layers", |p| {
            Layers::map::<From, To, O>(&from.layers, op, p)
        })?;
        let resample = path.push("resample", |p| {
            Resample::map::<From, To, O>(&from.resample, op, p)
        })?;
        Ok(Stage { layers, resample })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("layers", |p| {
            Layers::patch::<Target, Patch, O>(&mut target.layers, &patch.layers, op, p)
        })?;
        path.push("resample", |p| {
            Resample::patch::<Target, Patch, O>(&mut target.resample, &patch.resample, op, p)
        })
    }
}

// ConvNext

impl<Conv: Load, Norm: Load, FeedForward: Load, Add: Load> Load
    for ConvNext<Conv, Norm, FeedForward, Add>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let convolution = children.ask(l.field("convolution", "", Conv::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            let feedforward = children.ask(l.field("feedforward", "", FeedForward::load))?;
            let add = children.ask(l.field("add", "", Add::load))?;
            let node = match (convolution, norm, feedforward, add) {
                (Some(convolution), Some(norm), Some(feedforward), Some(add)) => Some(Self {
                    convolution,
                    norm,
                    feedforward,
                    add,
                }),
                _ => None,
            };
            children.node(node)
        })
    }
}

impl<Conv: Transfer, Norm: Transfer, FeedForward: Transfer, Add: Transfer> Transfer
    for ConvNext<Conv, Norm, FeedForward, Add>
{
    type In<X: Memory> = ConvNext<Conv::In<X>, Norm::In<X>, FeedForward::In<X>, Add::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let convolution = path.push("convolution", |p| {
            Conv::map::<From, To, O>(&from.convolution, op, p)
        })?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        let feedforward = path.push("feedforward", |p| {
            FeedForward::map::<From, To, O>(&from.feedforward, op, p)
        })?;
        let add = path.push("add", |p| Add::map::<From, To, O>(&from.add, op, p))?;
        Ok(ConvNext {
            convolution,
            norm,
            feedforward,
            add,
        })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("convolution", |p| {
            Conv::patch::<Target, Patch, O>(&mut target.convolution, &patch.convolution, op, p)
        })?;
        path.push("norm", |p| {
            Norm::patch::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })?;
        path.push("feedforward", |p| {
            FeedForward::patch::<Target, Patch, O>(
                &mut target.feedforward,
                &patch.feedforward,
                op,
                p,
            )
        })?;
        path.push("add", |p| {
            Add::patch::<Target, Patch, O>(&mut target.add, &patch.add, op, p)
        })
    }
}

// Stack

impl<First: Load, Layer: Load, const REPEATS: usize> Load for Stack<First, Layer, REPEATS> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let first = children.ask(l.field("first", "", First::load))?;
            let layers = children.ask(l.field("layers", "", <[Layer; REPEATS]>::load))?;
            children
                .node(first.zip(layers))
                .map(|(first, layers)| Self { first, layers })
        })
    }
}

impl<First: Transfer, Layer: Transfer, const REPEATS: usize> Transfer
    for Stack<First, Layer, REPEATS>
{
    type In<X: Memory> = Stack<First::In<X>, Layer::In<X>, REPEATS>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let first = path.push("first", |p| First::map::<From, To, O>(&from.first, op, p))?;
        let layers = path.push("layers", |p| {
            <[Layer; REPEATS] as Transfer>::map::<From, To, O>(&from.layers, op, p)
        })?;
        Ok(Stack { first, layers })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("first", |p| {
            First::patch::<Target, Patch, O>(&mut target.first, &patch.first, op, p)
        })?;
        path.push("layers", |p| {
            <[Layer; REPEATS] as Transfer>::patch::<Target, Patch, O>(
                &mut target.layers,
                &patch.layers,
                op,
                p,
            )
        })
    }
}

// AntiAliased

fn filter_bands<X: M>(
    loader: &mut Loader<'_>,
) -> Result<(RawReader<bf16>, RawReader<bf16>), LoadError> {
    let taps = |l: &mut Loader<'_>| -> Result<[f32; 12], LoadError> {
        let taps = l.floats(&[1, 1, 12])?;
        Ok(taps.try_into().expect("twelve taps, the shape checked"))
    };
    let mut children = Children::default();
    let up = children.ask(loader.field("up", "upsample.filter", taps))?;
    let down = children.ask(loader.field("down", "downsample.lowpass.filter", taps))?;
    let (up, down) = children.node(up.zip(down))?;
    let part = |weight: f32, split: usize| {
        let high = bf16::from_f32(weight);
        [high, bf16::from_f32(weight - high.to_f32())][split]
    };
    let mut upsampling = Vec::with_capacity(512);
    for quad in 0..4 {
        for phase in 0..2 {
            for pair in 0..2 {
                for split in 0..2 {
                    for term in 0..2 {
                        for lag in 0..8 {
                            let m = (8 * term + lag) as isize - (4 * pair + quad) as isize;
                            let tap = 15 + phase as isize - 2 * m;
                            let weight = if (2..=8).contains(&m) && (0..12).contains(&tap) {
                                2.0 * up[tap as usize]
                            } else {
                                0.0
                            };
                            upsampling.push(part(weight, split));
                        }
                    }
                }
            }
        }
    }
    let mut lowpass = Vec::with_capacity(512);
    for lane in 0..8 {
        for split in 0..2 {
            for term in 0..2 {
                for reach in 0..16 {
                    let tap = (16 * term + reach) as isize - 2 * lane as isize;
                    let weight = if (0..12).contains(&tap) {
                        down[tap as usize]
                    } else {
                        0.0
                    };
                    lowpass.push(part(weight, split));
                }
            }
        }
    }
    let upsampling = upsampling.repeat(X::SIZE);
    let lowpass = lowpass.repeat(X::SIZE);
    Ok((
        Arc::new(move || Ok(upsampling.clone())),
        Arc::new(move || Ok(lowpass.clone())),
    ))
}

impl<C: AxisName, X: M + 'static, U, D, I, F> Load for AntiAliased<C, X, U, D, I, F>
where
    (U, D): Target<(RawReader<bf16>, RawReader<bf16>)>,
    Snake<C, X, I, F>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let bands = children.ask(load_raw_pair(l, filter_bands::<X>))?;
            let snake = children.ask(l.field("snake", "act", Snake::<C, X, I, F>::load))?;
            let ((up, down), snake) = children.node(bands.zip(snake))?;
            Ok(Self {
                up: ConvolutionTranspose {
                    weight: up,
                    bias: (),
                    pads: PhantomData,
                },
                snake,
                down: Convolution {
                    weight: down,
                    bias: (),
                    pads: PhantomData,
                },
            })
        })
    }
}

impl<C: AxisName, X: M, U: Transfer, D: Transfer, I: Transfer, F: Transfer> Transfer
    for AntiAliased<C, X, U, D, I, F>
{
    type In<T: Memory> = AntiAliased<C, X, U::In<T>, D::In<T>, I::In<T>, F::In<T>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let up = path.push("up", |p| {
            ConvolutionTranspose::<U, (), 2>::map::<From, To, O>(&from.up, op, p)
        })?;
        let snake = path.push("snake", |p| {
            Snake::<C, X, I, F>::map::<From, To, O>(&from.snake, op, p)
        })?;
        let down = path.push("down", |p| {
            Convolution::<D, (), 2>::map::<From, To, O>(&from.down, op, p)
        })?;
        Ok(AntiAliased { up, snake, down })
    }

    fn patch<'a, Target: Memory, Patch: Memory, O: PatchOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("up", |p| {
            ConvolutionTranspose::<U, (), 2>::patch::<Target, Patch, O>(
                &mut target.up,
                &patch.up,
                op,
                p,
            )
        })?;
        path.push("snake", |p| {
            Snake::<C, X, I, F>::patch::<Target, Patch, O>(&mut target.snake, &patch.snake, op, p)
        })?;
        path.push("down", |p| {
            Convolution::<D, (), 2>::patch::<Target, Patch, O>(&mut target.down, &patch.down, op, p)
        })
    }
}
