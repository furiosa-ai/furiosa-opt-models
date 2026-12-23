//! Stage-1 [`Load`], Stage-2 [`Transfer`], and [`Footprint`] implementations for decoder root
//! structs and config-derived rotary/paging tables.

use std::f32::consts::FRAC_PI_2;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

use furiosa_opt_kernels::models::decoder::attention::{
    ForCausalLM, ForSequenceClassification, Geometry, LayerType, Model, llama, qwen3,
};
use furiosa_opt_kernels::models::decoder::{
    GatheredLogits, HeadNorm, ProjectedHeads, Scaled, form, launch,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::ops::attention::gqa::Cache;
use furiosa_opt_kernels::ops::index::table::BlockIndex;
use furiosa_opt_kernels::ops::rotary::{
    self, Coefficients, Component, PairFrequencies, SplitHalf,
    group::{InputHalf, OutputHalf},
};
use furiosa_opt_kernels::tensor::form::nvfp4::W4A16;
use furiosa_opt_kernels::tensor::mapping::Packets;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{
    Children, Footprint, LeafOp, Load, LoadError, Loader, OverwriteOp, Path, Transfer, ZipOp,
};
use crate::config;
use crate::config::scaling::{Spectra, Spectrum};
use crate::tensor::{Delta, Source, Storage};

// ForCausalLM

impl<G: Geometry, Inner: Footprint, Head: Footprint, P> Footprint
    for ForCausalLM<G, Inner, Head, P>
{
    const SIZE: usize = Inner::SIZE + Head::SIZE;
}

impl<G: Geometry, Inner: Load, Head: Load, P> Load for ForCausalLM<G, Inner, Head, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        let targets: &[&str] = match G::TIED_EMBEDDINGS {
            true => &["model.embed_tokens"],
            false => &[],
        };
        loader.strict(|l| {
            l.ties(targets, |l| {
                let mut children = Children::default();
                let model = children.ask(l.field("model", "model", Inner::load))?;
                let lm_head = children.ask({
                    let check = match l.is_optional() {
                        true => Ok(()),
                        false => l.tying("tie_word_embeddings", G::TIED_EMBEDDINGS),
                    };
                    check.and_then(|()| match G::TIED_EMBEDDINGS {
                        true => l.tied("lm_head", "lm_head", "model.embed_tokens", Head::load),
                        false => l.field("lm_head", "lm_head", Head::load),
                    })
                })?;
                children
                    .node(model.zip(lm_head))
                    .map(|(model, lm_head)| Self {
                        size: PhantomData,
                        form: PhantomData,
                        model,
                        lm_head,
                    })
            })
        })
    }
}

impl<G: Geometry, Inner: Transfer, Head: Transfer, P> Transfer for ForCausalLM<G, Inner, Head, P> {
    type In<X: Memory> = ForCausalLM<G, Inner::In<X>, Head::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let model = path.push("model", |p| Inner::map::<From, To, O>(&from.model, op, p))?;
        let lm_head = path.push("lm_head", |p| {
            Head::map::<From, To, O>(&from.lm_head, op, p)
        })?;
        Ok(ForCausalLM {
            size: PhantomData,
            form: PhantomData,
            model,
            lm_head,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let model = path.push("model", |p| {
            Inner::zip::<Base, Patch, Out, O>(&base.model, &patch.model, op, p)
        })?;
        let lm_head = path.push("lm_head", |p| {
            Head::zip::<Base, Patch, Out, O>(&base.lm_head, &patch.lm_head, op, p)
        })?;
        Ok(ForCausalLM {
            size: PhantomData,
            form: PhantomData,
            model,
            lm_head,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            Inner::overwrite::<Target, Patch, O>(&mut target.model, &patch.model, op, p)
        })?;
        path.push("lm_head", |p| {
            Head::overwrite::<Target, Patch, O>(&mut target.lm_head, &patch.lm_head, op, p)
        })
    }
}

// Model

impl<G: Geometry, Body: Footprint, Rotary: Footprint, P> Footprint for Model<G, Body, Rotary, P> {
    const SIZE: usize = Body::SIZE + Rotary::SIZE;
}

impl<G: Geometry, Body: Load, Rotary: Load, P> Load for Model<G, Body, Rotary, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let body = children.ask(l.field("body", "", Body::load))?;
            let rotary_emb = children.ask(l.field("rotary_emb", "rotary_emb", Rotary::load))?;
            children
                .node(body.zip(rotary_emb))
                .map(|(body, rotary_emb)| Self {
                    size: PhantomData,
                    form: PhantomData,
                    body,
                    rotary_emb,
                })
        })
    }
}

impl<G: Geometry, Body: Transfer, Rotary: Transfer, P> Transfer for Model<G, Body, Rotary, P> {
    type In<X: Memory> = Model<G, Body::In<X>, Rotary::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let body = path.push("body", |p| Body::map::<From, To, O>(&from.body, op, p))?;
        let rotary_emb = path.push("rotary_emb", |p| {
            Rotary::map::<From, To, O>(&from.rotary_emb, op, p)
        })?;
        Ok(Model {
            size: PhantomData,
            form: PhantomData,
            body,
            rotary_emb,
        })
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
        let rotary_emb = path.push("rotary_emb", |p| {
            Rotary::zip::<Base, Patch, Out, O>(&base.rotary_emb, &patch.rotary_emb, op, p)
        })?;
        Ok(Model {
            size: PhantomData,
            form: PhantomData,
            body,
            rotary_emb,
        })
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
        path.push("rotary_emb", |p| {
            Rotary::overwrite::<Target, Patch, O>(&mut target.rotary_emb, &patch.rotary_emb, op, p)
        })
    }
}

// ForSequenceClassification

impl<G: Geometry, Inner: Footprint, Score: Footprint, P> Footprint
    for ForSequenceClassification<G, Inner, Score, P>
{
    const SIZE: usize = Inner::SIZE + Score::SIZE;
}

impl<G: Geometry, Inner: Load, Score: Load, P> Load
    for ForSequenceClassification<G, Inner, Score, P>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let model = children.ask(l.field("model", "model", Inner::load))?;
            let score = children.ask(l.field("score", "score", Score::load))?;
            children.node(model.zip(score)).map(|(model, score)| Self {
                size: PhantomData,
                form: PhantomData,
                model,
                score,
            })
        })
    }
}

impl<G: Geometry, Inner: Transfer, Score: Transfer, P> Transfer
    for ForSequenceClassification<G, Inner, Score, P>
{
    type In<X: Memory> = ForSequenceClassification<G, Inner::In<X>, Score::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let model = path.push("model", |p| Inner::map::<From, To, O>(&from.model, op, p))?;
        let score = path.push("score", |p| Score::map::<From, To, O>(&from.score, op, p))?;
        Ok(ForSequenceClassification {
            size: PhantomData,
            form: PhantomData,
            model,
            score,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let model = path.push("model", |p| {
            Inner::zip::<Base, Patch, Out, O>(&base.model, &patch.model, op, p)
        })?;
        let score = path.push("score", |p| {
            Score::zip::<Base, Patch, Out, O>(&base.score, &patch.score, op, p)
        })?;
        Ok(ForSequenceClassification {
            size: PhantomData,
            form: PhantomData,
            model,
            score,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            Inner::overwrite::<Target, Patch, O>(&mut target.model, &patch.model, op, p)
        })?;
        path.push("score", |p| {
            Score::overwrite::<Target, Patch, O>(&mut target.score, &patch.score, op, p)
        })
    }
}

// GatheredLogits

impl<Projection: Footprint, P> Footprint for GatheredLogits<Projection, P> {
    const SIZE: usize = Projection::SIZE;
}

impl<Projection: Load, P> Load for GatheredLogits<Projection, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("projection", "", Projection::load)
                .map(|projection| Self {
                    projection,
                    placement: PhantomData,
                })
        })
    }
}

impl<Projection: Transfer, P> Transfer for GatheredLogits<Projection, P> {
    type In<X: Memory> = GatheredLogits<Projection::In<X>, P>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::map::<From, To, O>(&from.projection, op, p)
        })?;
        Ok(GatheredLogits {
            projection,
            placement: PhantomData,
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
        Ok(GatheredLogits {
            projection,
            placement: PhantomData,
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
        })
    }
}

// ProjectedHeads

impl<Projection: Footprint, View> Footprint for ProjectedHeads<Projection, View> {
    const SIZE: usize = Projection::SIZE;
}

impl<Projection: Load, View> Load for ProjectedHeads<Projection, View> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("projection", "", Projection::load)
                .map(|projection| Self {
                    projection,
                    view: PhantomData,
                })
        })
    }
}

impl<Projection: Transfer, View> Transfer for ProjectedHeads<Projection, View> {
    type In<X: Memory> = ProjectedHeads<Projection::In<X>, View>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let projection = path.push("projection", |p| {
            Projection::map::<From, To, O>(&from.projection, op, p)
        })?;
        Ok(ProjectedHeads {
            projection,
            view: PhantomData,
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
        Ok(ProjectedHeads {
            projection,
            view: PhantomData,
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
        })
    }
}

// HeadNorm

impl<Heads: Footprint, Norm: Footprint> Footprint for HeadNorm<Heads, Norm> {
    const SIZE: usize = Heads::SIZE + Norm::SIZE;
}

impl<Heads: Load, Norm: Load> Load for HeadNorm<Heads, Norm> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let heads = children.ask(l.field("heads", "", Heads::load))?;
            let norm = children.ask(l.field("norm", "", Norm::load))?;
            children
                .node(heads.zip(norm))
                .map(|(heads, norm)| Self { heads, norm })
        })
    }
}

impl<Heads: Transfer, Norm: Transfer> Transfer for HeadNorm<Heads, Norm> {
    type In<X: Memory> = HeadNorm<Heads::In<X>, Norm::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let heads = path.push("heads", |p| Heads::map::<From, To, O>(&from.heads, op, p))?;
        let norm = path.push("norm", |p| Norm::map::<From, To, O>(&from.norm, op, p))?;
        Ok(HeadNorm { heads, norm })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let heads = path.push("heads", |p| {
            Heads::zip::<Base, Patch, Out, O>(&base.heads, &patch.heads, op, p)
        })?;
        let norm = path.push("norm", |p| {
            Norm::zip::<Base, Patch, Out, O>(&base.norm, &patch.norm, op, p)
        })?;
        Ok(HeadNorm { heads, norm })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("heads", |p| {
            Heads::overwrite::<Target, Patch, O>(&mut target.heads, &patch.heads, op, p)
        })?;
        path.push("norm", |p| {
            Norm::overwrite::<Target, Patch, O>(&mut target.norm, &patch.norm, op, p)
        })
    }
}

// Scaled

impl<Op: Footprint> Footprint for Scaled<Op> {
    const SIZE: usize = Op::SIZE;
}

impl<Op: Load> Load for Scaled<Op> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| l.field("0", "", Op::load).map(Self))
    }
}

impl<Op: Transfer> Transfer for Scaled<Op> {
    type In<X: Memory> = Scaled<Op::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("0", |p| Op::map::<From, To, O>(&from.0, op, p))
            .map(Scaled)
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("0", |p| {
            Op::zip::<Base, Patch, Out, O>(&base.0, &patch.0, op, p)
        })
        .map(Scaled)
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("0", |p| {
            Op::overwrite::<Target, Patch, O>(&mut target.0, &patch.0, op, p)
        })
    }
}

// qwen3::fp8::ForCausalLM

impl<Inner: Footprint> Footprint for qwen3::fp8::ForCausalLM<Inner> {
    const SIZE: usize = Inner::SIZE;
}

impl<Inner: Load> Load for qwen3::fp8::ForCausalLM<Inner> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("model", "", Inner::load)
                .map(|model| Self { model })
        })
    }
}

impl<Inner: Transfer> Transfer for qwen3::fp8::ForCausalLM<Inner> {
    type In<X: Memory> = qwen3::fp8::ForCausalLM<Inner::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("model", |p| Inner::map::<From, To, O>(&from.model, op, p))
            .map(|model| qwen3::fp8::ForCausalLM { model })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("model", |p| {
            Inner::zip::<Base, Patch, Out, O>(&base.model, &patch.model, op, p)
        })
        .map(|model| qwen3::fp8::ForCausalLM { model })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            Inner::overwrite::<Target, Patch, O>(&mut target.model, &patch.model, op, p)
        })
    }
}

// llama::fp8::ForCausalLM

impl<Inner: Footprint> Footprint for llama::fp8::ForCausalLM<Inner> {
    const SIZE: usize = Inner::SIZE;
}

impl<Inner: Load> Load for llama::fp8::ForCausalLM<Inner> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            l.field("model", "", Inner::load)
                .map(|model| Self { model })
        })
    }
}

impl<Inner: Transfer> Transfer for llama::fp8::ForCausalLM<Inner> {
    type In<X: Memory> = llama::fp8::ForCausalLM<Inner::In<X>>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        path.push("model", |p| Inner::map::<From, To, O>(&from.model, op, p))
            .map(|model| llama::fp8::ForCausalLM { model })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        path.push("model", |p| {
            Inner::zip::<Base, Patch, Out, O>(&base.model, &patch.model, op, p)
        })
        .map(|model| llama::fp8::ForCausalLM { model })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            Inner::overwrite::<Target, Patch, O>(&mut target.model, &patch.model, op, p)
        })
    }
}

// llama::nvfp4::Calibration & ForCausalLM

type Nvfp4Inner<X> = ForCausalLM<
    llama::nvfp4::Size,
    launch::Over<llama::nvfp4::Size, llama::nvfp4::Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
    qwen3::LmHead<llama::nvfp4::Size, X>,
    form::Nvfp4BlockScaled<W4A16>,
>;

fn validate_calibration(loader: &mut Loader<'_>) -> Result<llama::nvfp4::Calibration, LoadError> {
    let mut children = Children::default();
    let mut all_ok = true;
    for layer in 0..llama::nvfp4::DEPTH {
        for (kind, leaf) in [("k", "k_scale"), ("v", "v_scale")] {
            let path = format!("model.layers.{layer}.self_attn.{kind}_proj");
            let read = loader.field("cache", &path, |l| nvfp4_scales(l, [leaf]).map(drop));
            if children.ask(read)?.is_none() {
                all_ok = false;
            }
        }
    }
    children.node(all_ok.then_some(llama::nvfp4::Calibration))
}

impl Footprint for llama::nvfp4::Calibration {
    const SIZE: usize = 0;
}

impl Load for llama::nvfp4::Calibration {
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| match l.is_optional() {
            true => l.optional(validate_calibration).map(|_| Self),
            false => validate_calibration(l),
        })
    }
}

impl Transfer for llama::nvfp4::Calibration {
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

impl<Mode: llama::nvfp4::Mode, X: Memory> Footprint for llama::nvfp4::ForCausalLM<Mode, X>
where
    Nvfp4Inner<X>: Footprint,
{
    const SIZE: usize = Nvfp4Inner::<X>::SIZE + llama::nvfp4::Calibration::SIZE;
}

impl<Mode: llama::nvfp4::Mode, X: Memory> Load for llama::nvfp4::ForCausalLM<Mode, X>
where
    Nvfp4Inner<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let mut children = Children::default();
            let model = children.ask(l.field("model", "", Nvfp4Inner::<X>::load))?;
            let calibration =
                children.ask(l.field("calibration", "", llama::nvfp4::Calibration::load))?;
            children
                .node(model.zip(calibration))
                .map(|(model, calibration)| Self {
                    model,
                    calibration,
                    mode: PhantomData,
                })
        })
    }
}

impl<Mode: llama::nvfp4::Mode> Transfer for llama::nvfp4::ForCausalLM<Mode, Hbm> {
    type In<X: Memory> = llama::nvfp4::ForCausalLM<Mode, X>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let model = path.push("model", |p| {
            <Nvfp4Inner<Hbm> as Transfer>::map::<From, To, O>(&from.model, op, p)
        })?;
        let calibration = path.push("calibration", |p| {
            llama::nvfp4::Calibration::map::<From, To, O>(&from.calibration, op, p)
        })?;
        Ok(llama::nvfp4::ForCausalLM {
            model,
            calibration,
            mode: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let model = path.push("model", |p| {
            <Nvfp4Inner<Hbm> as Transfer>::zip::<Base, Patch, Out, O>(
                &base.model,
                &patch.model,
                op,
                p,
            )
        })?;
        let calibration = path.push("calibration", |p| {
            llama::nvfp4::Calibration::zip::<Base, Patch, Out, O>(
                &base.calibration,
                &patch.calibration,
                op,
                p,
            )
        })?;
        Ok(llama::nvfp4::ForCausalLM {
            model,
            calibration,
            mode: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("model", |p| {
            <Nvfp4Inner<Hbm> as Transfer>::overwrite::<Target, Patch, O>(
                &mut target.model,
                &patch.model,
                op,
                p,
            )
        })?;
        path.push("calibration", |p| {
            llama::nvfp4::Calibration::overwrite::<Target, Patch, O>(
                &mut target.calibration,
                &patch.calibration,
                op,
                p,
            )
        })
    }
}

// Config-derived SplitHalf rotary table

impl<Head: AxisName, Position: AxisName> Load
    for SplitHalf<
        Head,
        Source<bf16, Chip, m![Position, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf]>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|l| {
            let spectrum: Spectrum =
                config::parse(l.source().config()).map_err(config::refusal_load)?;
            let frequencies = spectrum
                .bind::<Head, Head>()
                .map_err(config::refusal_load)?;
            let frequency = l.field("frequency", "", |_| {
                Source::new(move || {
                    let amplitude = f64::from(frequencies.amplitude());
                    let pairs = frequencies.pairs();
                    let table = (0..Position::SIZE).flat_map(|position| {
                        pairs.iter().flat_map(move |&frequency| {
                            let (sin, cos) = f64::from(position as f32 * frequency).sin_cos();
                            [cos, -sin, sin, cos]
                                .map(|value| bf16::from_f32((amplitude * value) as f32))
                        })
                    });
                    Ok(HostTensor::from_vec(
                        table.collect::<Vec<_>>().repeat(Chip::SIZE),
                    ))
                })
            });
            Ok(Self {
                frequency,
                head: PhantomData,
            })
        })
    }
}

impl<Head: AxisName, Position: AxisName> Load
    for SplitHalf<
        Head,
        Option<
            Source<bf16, Chip, m![Position, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf]>,
        >,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| {
            Ok(Self {
                frequency: None,
                head: PhantomData,
            })
        })
    }
}

// Config-derived key_value::Paging constants

fn paging_spectrum<Head: AxisName, Rotated: AxisName, Layer: LayerType>(
    loader: &mut Loader<'_>,
) -> Result<(PairFrequencies<Rotated>, usize), LoadError> {
    #[derive(Deserialize)]
    struct Trained {
        max_position_embeddings: NonZeroUsize,
    }
    let (spectrum, trained) = match Layer::NAME {
        None => {
            let document = loader.source().config();
            let spectrum: Spectrum = config::parse(document).map_err(config::refusal_load)?;
            let trained: Trained = config::parse(document).map_err(config::refusal_load)?;
            (spectrum, trained.max_position_embeddings)
        }
        Some(layer) => {
            let (_, spectra) = loader.config_value("rope_parameters")?;
            let spectra = serde_json::json!({ "rope_parameters": spectra });
            let spectrum = config::parse::<Spectra>(&spectra)
                .map_err(config::refusal_load)?
                .of(layer)
                .map_err(config::refusal_load)?
                .ok_or_else(|| LoadError::Unsupported {
                    name: "config.json:rope_parameters".into(),
                    reason: format!("layer type {layer:?} has no rotary spectrum"),
                })?;
            let key = match layer {
                "sliding_attention" => "sliding_window",
                _ => "max_position_embeddings",
            };
            let (_, trained) = loader.config_value(key)?;
            (
                spectrum,
                config::parse(trained).map_err(config::refusal_load)?,
            )
        }
    };
    let frequencies = spectrum
        .bind::<Head, Rotated>()
        .map_err(config::refusal_load)?;
    let positions = spectrum.context(trained);
    Ok((frequencies, positions))
}

fn paging_halves<Rotated: AxisName, Chips: M>(first: f32, second: f32) -> Vec<f32> {
    (0..Rotated::SIZE)
        .map(|index| match index < Rotated::SIZE / 2 {
            true => first,
            false => second,
        })
        .collect::<Vec<_>>()
        .repeat(Chips::SIZE)
}

fn paging_windows<Rows: AxisName, Windows: AxisName, Chips: M>(
    value: impl Fn(usize) -> i32,
) -> Vec<i32> {
    let lanes = <Packets<Rows> as M>::SIZE;
    (0..Windows::SIZE * lanes)
        .map(|at| match at % lanes < Rows::SIZE {
            true => value(at / lanes),
            false => 0,
        })
        .collect::<Vec<_>>()
        .repeat(Chips::SIZE)
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    X: Memory,
    Chips: M + 'static,
    Rotated: AxisName,
    Layer,
> Footprint for key_value::Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated, Layer>
where
    X::Tensor<f32, Chips, m![Rows, Rotated]>: Footprint,
    X::Tensor<f32, Chips, m![Rotated]>: Footprint,
    X::Tensor<i32, Chips, m![1]>: Footprint,
    X::Tensor<i32, Chips, m![Windows, { Packets<Rows> }]>: Footprint,
    X::Tensor<i32, Chips, m![Rows]>: Footprint,
    X::Tensor<f32, Chips, m![Rows, Cache]>: Footprint,
{
    const SIZE: usize = <X::Tensor<f32, Chips, m![Rows, Rotated]> as Footprint>::SIZE
        + 5 * <X::Tensor<f32, Chips, m![Rotated]> as Footprint>::SIZE
        + <X::Tensor<i32, Chips, m![1]> as Footprint>::SIZE
        + 2 * <X::Tensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Footprint>::SIZE
        + <X::Tensor<i32, Chips, m![Rows]> as Footprint>::SIZE
        + <X::Tensor<f32, Chips, m![Rows, Cache]> as Footprint>::SIZE;
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    Chips: M + 'static,
    Rotated: AxisName,
    Layer: LayerType,
> Load for key_value::Paging<Heads, Head, Rows, Windows, D, Storage, Chips, Rotated, Layer>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        const { assert!(Rotated::SIZE > 0 && Rotated::SIZE.is_multiple_of(16)) };
        loader.strict(|l| {
            let (frequencies, positions) = paging_spectrum::<Head, Rotated, Layer>(l)?;
            let window = positions.min(Windows::SIZE * Cache::SIZE);
            if window == 0 || window >= 1 << 24 {
                return Err(LoadError::InvalidData {
                    name: l.path(),
                    reason: format!("{positions} positions are no paged context extent"),
                });
            }
            let amplitude = frequencies.amplitude();
            let coefficients = l.field("coefficients", "coefficients", |l| {
                let low = l.field("low", "low", |l| {
                    let phase = l.field("phase", "phase", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                FRAC_PI_2, 0.0,
                            )))
                        })
                    });
                    let sign = l.field("sign", "sign", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                1.0, 1.0,
                            )))
                        })
                    });
                    Component { phase, sign }
                });
                let high = l.field("high", "high", |l| {
                    let phase = l.field("phase", "phase", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                0.0, FRAC_PI_2,
                            )))
                        })
                    });
                    let sign = l.field("sign", "sign", |_| {
                        Source::new(move || {
                            Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                                -1.0, 1.0,
                            )))
                        })
                    });
                    Component { phase, sign }
                });
                let amplitude = l.field("amplitude", "amplitude", |_| {
                    Source::new(move || {
                        Ok(HostTensor::from_vec(paging_halves::<Rotated, Chips>(
                            amplitude, amplitude,
                        )))
                    })
                });
                Coefficients {
                    low,
                    high,
                    amplitude,
                    shape: PhantomData,
                }
            });
            let frequencies = l.field("frequencies", "frequencies", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        frequencies.coordinates().repeat(Rows::SIZE * Chips::SIZE),
                    ))
                })
            });
            let window = l.field("window", "window", |_| {
                Source::new(move || Ok(HostTensor::from_vec(vec![window as i32; Chips::SIZE])))
            });
            let starts = l.field("starts", "starts", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        paging_windows::<Rows, Windows, Chips>(|w| -((w * Cache::SIZE) as i32)),
                    ))
                })
            });
            let block = (BlockIndex::SIZE * size_of::<i32>()) as i32;
            let rows = l.field("rows", "rows", |_| {
                Source::new(move || {
                    Ok(HostTensor::from_vec(
                        paging_windows::<Rows, Windows, Chips>(|w| w as i32 * block),
                    ))
                })
            });
            let zeros = l.field("zeros", "zeros", |_| {
                Source::new(move || Ok(HostTensor::from_vec(vec![0i32; Rows::SIZE * Chips::SIZE])))
            });
            let slots = l.field("slots", "slots", |_| {
                Source::new(move || {
                    let values: Vec<f32> = (0..Chips::SIZE * Rows::SIZE * Cache::SIZE)
                        .map(|at| (at % Cache::SIZE) as f32 + 0.5)
                        .collect();
                    Ok(HostTensor::from_vec(values))
                })
            });
            Ok(Self {
                frequencies,
                coefficients,
                window,
                starts,
                rows,
                zeros,
                slots,
                shape: PhantomData,
            })
        })
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    Chips: M + 'static,
    Rotated: AxisName,
    Layer,
> Load for key_value::Paging<Heads, Head, Rows, Windows, D, Delta, Chips, Rotated, Layer>
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, LoadError> {
        loader.strict(|_| {
            Ok(Self {
                frequencies: None,
                coefficients: Coefficients {
                    low: Component {
                        phase: None,
                        sign: None,
                    },
                    high: Component {
                        phase: None,
                        sign: None,
                    },
                    amplitude: None,
                    shape: PhantomData,
                },
                window: None,
                starts: None,
                rows: None,
                zeros: None,
                slots: None,
                shape: PhantomData,
            })
        })
    }
}

impl<
    Heads: AxisName,
    Head: AxisName,
    Rows: AxisName,
    Windows: AxisName,
    D,
    Chips: M + 'static,
    Rotated: AxisName,
    Layer,
> Transfer for key_value::Paging<Heads, Head, Rows, Windows, D, Hbm, Chips, Rotated, Layer>
{
    type In<X: Memory> = key_value::Paging<Heads, Head, Rows, Windows, D, X, Chips, Rotated, Layer>;

    fn map<'a, From: Memory, To: Memory, O: LeafOp<'a, From, To>>(
        from: &'a Self::In<From>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<To>, LoadError> {
        let coefficients = path.push("coefficients", |p| {
            let low = p.push("low", |p| {
                let phase = p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::map::<From, To, O>(
                        &from.coefficients.low.phase,
                        op,
                        p,
                    )
                })?;
                let sign = p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::map::<From, To, O>(
                        &from.coefficients.low.sign,
                        op,
                        p,
                    )
                })?;
                Ok::<_, LoadError>(Component { phase, sign })
            })?;
            let high = p.push("high", |p| {
                let phase = p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::map::<From, To, O>(
                        &from.coefficients.high.phase,
                        op,
                        p,
                    )
                })?;
                let sign = p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::map::<From, To, O>(
                        &from.coefficients.high.sign,
                        op,
                        p,
                    )
                })?;
                Ok::<_, LoadError>(Component { phase, sign })
            })?;
            let amplitude = p.push("amplitude", |p| {
                <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::map::<From, To, O>(
                    &from.coefficients.amplitude,
                    op,
                    p,
                )
            })?;
            Ok::<_, LoadError>(Coefficients {
                low,
                high,
                amplitude,
                shape: PhantomData,
            })
        })?;
        let frequencies = path.push("frequencies", |p| {
            <HbmTensor<f32, Chips, m![Rows, Rotated]> as Transfer>::map::<From, To, O>(
                &from.frequencies,
                op,
                p,
            )
        })?;
        let window = path.push("window", |p| {
            <HbmTensor<i32, Chips, m![1]> as Transfer>::map::<From, To, O>(&from.window, op, p)
        })?;
        let starts = path.push("starts", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::map::<From, To, O>(
                &from.starts,
                op,
                p,
            )
        })?;
        let rows = path.push("rows", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::map::<From, To, O>(
                &from.rows, op, p,
            )
        })?;
        let zeros = path.push("zeros", |p| {
            <HbmTensor<i32, Chips, m![Rows]> as Transfer>::map::<From, To, O>(&from.zeros, op, p)
        })?;
        let slots = path.push("slots", |p| {
            <HbmTensor<f32, Chips, m![Rows, Cache]> as Transfer>::map::<From, To, O>(
                &from.slots,
                op,
                p,
            )
        })?;
        Ok(key_value::Paging {
            frequencies,
            coefficients,
            window,
            starts,
            rows,
            zeros,
            slots,
            shape: PhantomData,
        })
    }

    fn zip<'a, Base: Memory, Patch: Memory, Out: Memory, O: ZipOp<'a, Base, Patch, Out>>(
        base: &'a Self::In<Base>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<Self::In<Out>, LoadError> {
        let coefficients = path.push("coefficients", |p| {
            let low = p.push("low", |p| {
                let phase = p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                        &base.coefficients.low.phase,
                        &patch.coefficients.low.phase,
                        op,
                        p,
                    )
                })?;
                let sign = p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                        &base.coefficients.low.sign,
                        &patch.coefficients.low.sign,
                        op,
                        p,
                    )
                })?;
                Ok::<_, LoadError>(Component { phase, sign })
            })?;
            let high = p.push("high", |p| {
                let phase = p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                        &base.coefficients.high.phase,
                        &patch.coefficients.high.phase,
                        op,
                        p,
                    )
                })?;
                let sign = p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                        &base.coefficients.high.sign,
                        &patch.coefficients.high.sign,
                        op,
                        p,
                    )
                })?;
                Ok::<_, LoadError>(Component { phase, sign })
            })?;
            let amplitude = p.push("amplitude", |p| {
                <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                    &base.coefficients.amplitude,
                    &patch.coefficients.amplitude,
                    op,
                    p,
                )
            })?;
            Ok::<_, LoadError>(Coefficients {
                low,
                high,
                amplitude,
                shape: PhantomData,
            })
        })?;
        let frequencies = path.push("frequencies", |p| {
            <HbmTensor<f32, Chips, m![Rows, Rotated]> as Transfer>::zip::<Base, Patch, Out, O>(
                &base.frequencies,
                &patch.frequencies,
                op,
                p,
            )
        })?;
        let window = path.push("window", |p| {
            <HbmTensor<i32, Chips, m![1]> as Transfer>::zip::<Base, Patch, Out, O>(
                &base.window,
                &patch.window,
                op,
                p,
            )
        })?;
        let starts = path.push("starts", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                O,
            >(&base.starts, &patch.starts, op, p)
        })?;
        let rows = path.push("rows", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::zip::<
                Base,
                Patch,
                Out,
                O,
            >(&base.rows, &patch.rows, op, p)
        })?;
        let zeros = path.push("zeros", |p| {
            <HbmTensor<i32, Chips, m![Rows]> as Transfer>::zip::<Base, Patch, Out, O>(
                &base.zeros,
                &patch.zeros,
                op,
                p,
            )
        })?;
        let slots = path.push("slots", |p| {
            <HbmTensor<f32, Chips, m![Rows, Cache]> as Transfer>::zip::<Base, Patch, Out, O>(
                &base.slots,
                &patch.slots,
                op,
                p,
            )
        })?;
        Ok(key_value::Paging {
            frequencies,
            coefficients,
            window,
            starts,
            rows,
            zeros,
            slots,
            shape: PhantomData,
        })
    }

    fn overwrite<'a, Target: Memory, Patch: Memory, O: OverwriteOp<'a, Target, Patch>>(
        target: &mut Self::In<Target>,
        patch: &'a Self::In<Patch>,
        op: &mut O,
        path: &mut Path,
    ) -> Result<(), LoadError> {
        path.push("coefficients", |p| {
            p.push("low", |p| {
                p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                        &mut target.coefficients.low.phase,
                        &patch.coefficients.low.phase,
                        op,
                        p,
                    )
                })?;
                p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                        &mut target.coefficients.low.sign,
                        &patch.coefficients.low.sign,
                        op,
                        p,
                    )
                })
            })?;
            p.push("high", |p| {
                p.push("phase", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                        &mut target.coefficients.high.phase,
                        &patch.coefficients.high.phase,
                        op,
                        p,
                    )
                })?;
                p.push("sign", |p| {
                    <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                        &mut target.coefficients.high.sign,
                        &patch.coefficients.high.sign,
                        op,
                        p,
                    )
                })
            })?;
            p.push("amplitude", |p| {
                <HbmTensor<f32, Chips, m![Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                    &mut target.coefficients.amplitude,
                    &patch.coefficients.amplitude,
                    op,
                    p,
                )
            })
        })?;
        path.push("frequencies", |p| {
            <HbmTensor<f32, Chips, m![Rows, Rotated]> as Transfer>::overwrite::<Target, Patch, O>(
                &mut target.frequencies,
                &patch.frequencies,
                op,
                p,
            )
        })?;
        path.push("window", |p| {
            <HbmTensor<i32, Chips, m![1]> as Transfer>::overwrite::<Target, Patch, O>(
                &mut target.window,
                &patch.window,
                op,
                p,
            )
        })?;
        path.push("starts", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::overwrite::<
                Target,
                Patch,
                O,
            >(&mut target.starts, &patch.starts, op, p)
        })?;
        path.push("rows", |p| {
            <HbmTensor<i32, Chips, m![Windows, { Packets<Rows> }]> as Transfer>::overwrite::<
                Target,
                Patch,
                O,
            >(&mut target.rows, &patch.rows, op, p)
        })?;
        path.push("zeros", |p| {
            <HbmTensor<i32, Chips, m![Rows]> as Transfer>::overwrite::<Target, Patch, O>(
                &mut target.zeros,
                &patch.zeros,
                op,
                p,
            )
        })?;
        path.push("slots", |p| {
            <HbmTensor<f32, Chips, m![Rows, Cache]> as Transfer>::overwrite::<Target, Patch, O>(
                &mut target.slots,
                &patch.slots,
                op,
                p,
            )
        })
    }
}
