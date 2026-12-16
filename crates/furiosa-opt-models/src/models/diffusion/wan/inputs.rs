//! The component contracts of a single-transformer Wan 2.1 text-to-video snapshot.

use super::{Config, Transformer, located, sampling, text, video};
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::Family;
use crate::models::config::{self, Absent, Literal};
use serde::Deserialize;
use std::path::Path;

/// Checked component documents and the corresponding tensor mappings.
/// Placement reads the weights directly into their device layouts.
pub struct Inputs {
    source: Checkpoint,
    text: text::Config,
    video: video::Config,
}

/// The three resident components, loaded together under one strict name traversal.
pub struct Weights {
    pub transformer: Box<Transformer>,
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
    transformer_2: Absent,
    #[serde(default)]
    boundary_ratio: Absent,
    #[serde(default)]
    quantization_config: Absent,
}

impl Inputs {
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
            transformer_2: Absent,
            boundary_ratio: Absent,
            quantization_config: Absent,
        } = config::parse(&source.document(Path::new(index))?)
            .map_err(|error| located(index, error))?;
        let scheduler = "scheduler/scheduler_config.json";
        sampling::validate_scheduler(&source.document(Path::new(scheduler))?)
            .map_err(|error| located(scheduler, error))?;
        Config::parse(&source.config()["transformer"])
            .map_err(|error| located("transformer/config.json", error))?;
        let text = text::Config::parse(&source.config()["text_encoder"])
            .map_err(|error| located("text_encoder/config.json", error))?;
        let video = video::Config::from_checkpoint(source)
            .map_err(|error| located("vae/config.json", error))?;
        Ok(Self {
            source: source.clone(),
            text,
            video,
        })
    }

    /// Read each component at its checkpoint prefix, checking the entire pipeline
    /// for unclaimed weights, including weights outside the known component folders.
    pub fn load(self, context: &mut Context<'_>) -> Result<Weights, LoadError> {
        let source = &self.source;
        context.checkpoint(source, |cx| {
            let transformer = cx.field("transformer", "transformer", |cx| {
                Transformer::load(cx, source).map(Box::new)
            })?;
            let text = cx.field("text_encoder", "text_encoder", |cx| {
                text::UMT5EncoderModel::load_with_config(cx, source, &self.text)
            })?;
            let decoder = cx.field("vae", "vae", |cx| {
                video::Decoder::load_with_config(cx, source, &self.video)
            })?;
            Ok(Weights {
                transformer,
                text,
                decoder,
            })
        })
    }
}
