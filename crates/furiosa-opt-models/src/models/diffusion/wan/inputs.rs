//! Checked components of single- and dual-transformer Wan text-to-video snapshots.

use super::sampling::Profile;
use super::{
    denoiser::{Config, Transformer},
    located, sampling, text, video,
};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::Family;
use crate::models::config::{self, Absent, Literal};
use crate::tensor::memory::{Hbm, Memory};
use serde::Deserialize;
use std::path::Path;

/// Checked component documents and the corresponding tensor mappings.
pub struct Inputs {
    source: Checkpoint,
    profile: Profile,
    text: text::Config,
    video: video::Config,
}

/// Single-transformer weights stay resident. For a high/low pair, the caller chooses
/// storage for the two stacks of blocks. Both experts keep their boundary stages in HBM.
pub enum Experts<X: Memory> {
    Single(Box<Transformer>),
    Pair {
        high: Box<Transformer<X>>,
        low: Box<Transformer<X>>,
    },
}

/// The components of one strict checkpoint traversal.
pub struct Weights<X: Memory> {
    pub experts: Experts<X>,
    pub text: text::UMT5EncoderModel,
    pub decoder: video::Decoder,
}

/// The original index names the component classes. Merging config.json files into
/// the checkpoint configuration replaces some of those names with documents.
#[derive(Deserialize)]
struct Index {
    #[serde(rename = "_class_name")]
    class: Literal<"WanPipeline">,
    scheduler: (Literal<"diffusers">, Literal<"UniPCMultistepScheduler">),
    tokenizer: (Literal<"transformers">, Literal<"T5TokenizerFast">),
    text_encoder: (Literal<"transformers">, Literal<"UMT5EncoderModel">),
    transformer: (Literal<"diffusers">, Literal<"WanTransformer3DModel">),
    vae: (Literal<"diffusers">, Literal<"AutoencoderKLWan">),
    #[serde(default)]
    transformer_2: Option<(Literal<"diffusers">, Literal<"WanTransformer3DModel">)>,
    #[serde(default)]
    boundary_ratio: Option<f64>,
    #[serde(default)]
    quantization_config: Absent,
}

impl Inputs {
    /// The model policy selected from the checked original component index.
    pub fn profile(&self) -> Profile {
        self.profile
    }

    /// Check component compatibility before reading a weight or allocating device memory.
    pub fn read(source: &Checkpoint) -> Result<Self, LoadError> {
        let index = "model_index.json";
        let Index {
            class: Literal,
            scheduler: (Literal, Literal),
            tokenizer: (Literal, Literal),
            text_encoder: (Literal, Literal),
            transformer: (Literal, Literal),
            vae: (Literal, Literal),
            transformer_2,
            boundary_ratio,
            quantization_config: Absent,
        } = config::parse(&source.document(Path::new(index))?)
            .map_err(|error| located(index, error))?;
        let profile = if transformer_2.is_some() {
            Profile::Wan22
        } else {
            Profile::Wan21
        };
        config::compiled(
            "boundary_ratio for transformer_2",
            boundary_ratio,
            profile.boundary_ratio(),
        )
        .map_err(|error| located(index, error))?;
        let scheduler = "scheduler/scheduler_config.json";
        sampling::validate_scheduler(&source.document(Path::new(scheduler))?)
            .map_err(|error| located(scheduler, error))?;
        Config::parse(&source.config()["transformer"])
            .map_err(|error| located("transformer/config.json", error))?;
        if profile == Profile::Wan22 {
            Config::parse(&source.config()["transformer_2"])
                .map_err(|error| located("transformer_2/config.json", error))?;
        }
        let text = text::Config::parse(&source.config()["text_encoder"])
            .map_err(|error| located("text_encoder/config.json", error))?;
        let video = video::Config::from_checkpoint(source)
            .map_err(|error| located("vae/config.json", error))?;
        Ok(Self {
            source: source.clone(),
            profile,
            text,
            video,
        })
    }

    /// Read each component at its checkpoint prefix, checking the entire pipeline
    /// for unclaimed weights, including weights outside the known component folders.
    pub fn load<X: Memory>(self, context: &mut Context<'_>) -> Result<Weights<X>, LoadError>
    where
        for<'a> Transformer<X>: Load<&'a Checkpoint>,
    {
        let source = &self.source;
        context.checkpoint(source, |cx| {
            let experts = match self.profile {
                Profile::Wan21 => {
                    Experts::Single(cx.field("transformer", "transformer", |cx| {
                        Transformer::<Hbm>::load(cx, source).map(Box::new)
                    })?)
                }
                Profile::Wan22 => Experts::Pair {
                    high: cx.field("transformer", "transformer", |cx| {
                        Transformer::<X>::load(cx, source).map(Box::new)
                    })?,
                    low: cx.field("transformer_2", "transformer_2", |cx| {
                        Transformer::<X>::load(cx, source).map(Box::new)
                    })?,
                },
            };
            let text = cx.field("text_encoder", "text_encoder", |cx| {
                text::UMT5EncoderModel::load_with_config(cx, source, &self.text)
            })?;
            let decoder = cx.field("vae", "vae", |cx| {
                video::Decoder::load_with_config(cx, source, &self.video)
            })?;
            Ok(Weights {
                experts,
                text,
                decoder,
            })
        })
    }
}
