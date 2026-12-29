//! Stage-1 [`Load`] and Stage-2 [`Transfer`](crate::checkpoint::Transfer) implementations for
//! decoder root structs and config-derived rotary tables.

use std::marker::PhantomData;
use std::sync::Arc;

use furiosa_opt_kernels::models::decoder::{
    BaseModel, ForCausalLM, ForSequenceClassification, GatheredLogits, Geometry, HeadNorm, Over,
    ProjectedHeads, Scaled, form, llama, qwen3,
};
use furiosa_opt_kernels::ops::rotary::{
    self, SplitHalf,
    group::{InputHalf, OutputHalf},
};
use furiosa_opt_kernels::tensor::memory::{Dram, Memory};
use furiosa_opt_kernels::tensor::parallel::Chip;
use furiosa_opt_kernels::tensor::quantization::nvfp4::W4A16;
use furiosa_opt_std::prelude::*;

use super::load_raw_const;
use crate::Error;
use crate::checkpoint::config;
use crate::checkpoint::config::scaling::Spectrum;
use crate::checkpoint::quantization::nvfp4_scales;
use crate::checkpoint::{Children, Load, Loader};
use crate::tensor::Source;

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
    [Body, Rotary; G: Geometry, P] BaseModel<G, Body, Rotary, P>;
    In<X> = BaseModel<G, Body::In<X>, Rotary::In<X>, P>;
    BaseModel::new { body: Body = "", rotary_emb: Rotary }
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
    qwen3::fp8::ForCausalLM<Inner> { model: Inner = "" }
}

parameters! {
    llama::fp8::ForCausalLM<Inner> { model: Inner = "" }
}

// llama::nvfp4::Calibration & ForCausalLM

type Nvfp4Inner<X> = ForCausalLM<
    llama::nvfp4::Size<"8B">,
    Over<llama::nvfp4::Size<"8B">, llama::nvfp4::Body<X>, form::Nvfp4BlockScaled<W4A16>, X>,
    qwen3::LmHead<llama::nvfp4::Size<"8B">, X>,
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

impl<Mode: llama::nvfp4::Mode, X: Memory> Load for llama::nvfp4::ForCausalLM<Mode, X>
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
                .map(|(model, calibration)| Self {
                    model,
                    calibration,
                    mode: PhantomData,
                })
        })
    }
}

leaves! {
    [; Mode: llama::nvfp4::Mode] llama::nvfp4::ForCausalLM<Mode, Dram>;
    In<X> = llama::nvfp4::ForCausalLM<Mode, X>;
    { model: Nvfp4Inner<Dram>, calibration: llama::nvfp4::Calibration; mode: PhantomData }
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
            let frequency = l.field("frequency", "", |l| {
                load_raw_const::<bf16, _>(l, |_| {
                    Ok(Arc::new(move || {
                        let amplitude = f64::from(frequencies.amplitude());
                        let pairs = frequencies.pairs();
                        let table = (0..Position::SIZE).flat_map(|position| {
                            pairs.iter().flat_map(move |&frequency| {
                                let (sin, cos) = f64::from(position as f32 * frequency).sin_cos();
                                [cos, -sin, sin, cos]
                                    .map(|value| bf16::from_f32((amplitude * value) as f32))
                            })
                        });
                        Ok(table.collect::<Vec<_>>().repeat(Chip::SIZE))
                    }))
                })
            })?;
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
