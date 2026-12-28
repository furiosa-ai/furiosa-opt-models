//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! decoder root structs and config-derived rotary/paging tables.

use std::f32::consts::FRAC_PI_2;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

use furiosa_opt_kernels::Optimized;
use furiosa_opt_kernels::models::decoder::catalog::{Geometry, Model};
use furiosa_opt_kernels::models::decoder::{
    ForCausalLM, ForSequenceClassification, GatheredLogits, HeadNorm, Over, ProjectedHeads, Scaled,
    form, llama, qwen3,
};
use furiosa_opt_kernels::modules::attention::key_value;
use furiosa_opt_kernels::ops::functional::attention::gqa::Cache;
use furiosa_opt_kernels::ops::functional::attention::table::BlockIndex;
use furiosa_opt_kernels::ops::functional::rotary::group::{InputHalf, OutputHalf};
use furiosa_opt_kernels::ops::functional::rotary::{
    self, Coefficients, Component, PairFrequencies, SplitHalf,
};
use furiosa_opt_kernels::tensor::mapping::Packets;
use furiosa_opt_kernels::tensor::memory::{Hbm, Memory};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quant::nvfp4::W4A16;
use furiosa_opt_std::prelude::*;
use serde::Deserialize;

use crate::Error;
use crate::checkpoint::config;
use crate::checkpoint::config::scaling::Spectrum;
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{Children, Load, Loader};
use crate::tensor::{Delta, Lazy, Source};

// ForCausalLM

impl<G: Geometry, Inner: Load, Head: Load, P> Load for ForCausalLM<G, Inner, Head, P> {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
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
                    .map(|(model, lm_head)| Self::new(model, lm_head))
            })
        })
    }
}

leaves! {
    [Inner, Head; G: Geometry, P] ForCausalLM<G, Inner, Head, P>;
    In<X> = ForCausalLM<G, Inner::In<X>, Head::In<X>, P>;
    ForCausalLM::new { model: Inner, lm_head: Head }
}

parameters! {
    [Body, Rotary; G: Geometry, P] Model<G, Body, Rotary, P>;
    In<X> = Model<G, Body::In<X>, Rotary::In<X>, P>;
    Model::new { body: Body = "", rotary_emb: Rotary }
}

parameters! {
    [Inner, Score; G: Geometry, P] ForSequenceClassification<G, Inner, Score, P>;
    In<X> = ForSequenceClassification<G, Inner::In<X>, Score::In<X>, P>;
    ForSequenceClassification::new { model: Inner, score: Score }
}

parameters! {
    [Projection; P] GatheredLogits<Projection, P>;
    In<X> = GatheredLogits<Projection::In<X>, P>;
    GatheredLogits::new { projection: Projection = "" }
}

parameters! {
    [Projection; View] ProjectedHeads<Projection, View>;
    In<X> = ProjectedHeads<Projection::In<X>, View>;
    ProjectedHeads::new { projection: Projection = "" }
}

parameters! {
    HeadNorm<Heads, Norm> { heads: Heads = "", norm: Norm = "" }
}

parameters! {
    Scaled<Op> { 0: Op = "" }
}

parameters! {
    Optimized<Inner> { 0: Inner = "" }
}

// llama::nvfp4::Calibration & ForCausalLM

type Nvfp4Inner<X> = ForCausalLM<
    llama::nvfp4::Size,
    Over<llama::nvfp4::Size, llama::nvfp4::Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
    qwen3::LmHead<llama::nvfp4::Size, X>,
    form::Nvfp4BlockScaled<W4A16>,
>;

fn validate_calibration(loader: &mut Loader<'_>) -> Result<llama::nvfp4::Calibration, Error> {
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

impl Load for llama::nvfp4::Calibration {
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| match l.is_optional() {
            true => l.optional(validate_calibration).map(|_| Self),
            false => validate_calibration(l),
        })
    }
}

leaves! {
    llama::nvfp4::Calibration => Self,
}

impl<X: Memory> Load for llama::nvfp4::ForCausalLM<X>
where
    Nvfp4Inner<X>: Load,
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|l| {
            let mut children = Children::default();
            let model = children.ask(l.field("model", "", Nvfp4Inner::<X>::load))?;
            let calibration =
                children.ask(l.field("calibration", "", llama::nvfp4::Calibration::load))?;
            children
                .node(model.zip(calibration))
                .map(|(model, calibration)| Self { model, calibration })
        })
    }
}

leaves! {
    [] llama::nvfp4::ForCausalLM<Hbm>;
    In<X> = llama::nvfp4::ForCausalLM<X>;
    { model: Nvfp4Inner<Hbm>, calibration: llama::nvfp4::Calibration }
}

// Config-derived SplitHalf rotary table

impl<Head: AxisName, Position: AxisName> Load
    for SplitHalf<
        Head,
        Source<bf16, Chip, m![Position, { Symbol<rotary::Row<Head>> }, OutputHalf, InputHalf]>,
    >
{
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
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
    fn load(loader: &mut Loader<'_>) -> Result<Self, Error> {
        loader.strict(|_| {
            Ok(Self {
                frequency: None,
                head: PhantomData,
            })
        })
    }
}
