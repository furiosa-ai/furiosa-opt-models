//! Pair stateless engine executables with the weights owned by a serving execution group.

use engine::{decoder, encoder};
use furiosa_opt_engine::{self as engine, Checkpoint, LoadError, Weights};
use furiosa_opt_models::models::{Class, Implements};
use furiosa_opt_std::prelude::{AxisName, Device, Placement};
use std::io;

#[derive(Clone, Debug, Default)]
pub(crate) struct LoadOptions {
    decoder: decoder::Options,
    encoder: encoder::Options,
    media: bool,
    chips: Option<usize>,
}

#[derive(Clone, Debug)]
pub(crate) struct Config {
    architecture: &'static str,
    size: &'static str,
    class: Class,
    chips: usize,
    output: Option<decoder::Output>,
    pipeline: bool,
}
impl Config {
    pub fn architecture(&self) -> &'static str {
        self.architecture
    }
    pub fn size(&self) -> &'static str {
        self.size
    }
    pub fn class(&self) -> Class {
        self.class
    }
    pub fn chips(&self) -> usize {
        self.chips
    }
    pub fn output(&self) -> Option<decoder::Output> {
        self.output
    }
    pub fn is_pipeline(&self) -> bool {
        self.pipeline
    }
}
impl LoadOptions {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn chips(mut self, chips: usize) -> Result<Self, LoadError> {
        self.decoder = self.decoder.chips(chips)?;
        self.encoder = self.encoder.chips(chips)?;
        self.chips = Some(chips);
        Ok(self)
    }
    pub fn output(mut self, output: decoder::Output) -> Self {
        self.decoder = self.decoder.output(output);
        self
    }
    pub fn layers(mut self, layers: std::ops::Range<usize>) -> Self {
        self.decoder = self.decoder.layers(layers);
        self
    }
    pub fn encoder(mut self) -> Self {
        self.media = true;
        self
    }
    pub fn parse(&self, checkpoint: &Checkpoint) -> Result<Config, LoadError> {
        if self.media {
            let model = engine::Encoder::new(checkpoint, self.encoder.clone())?;
            return Ok(Config {
                architecture: model.architecture(),
                size: model.size(),
                class: model.class(),
                chips: model.chips(),
                output: None,
                pipeline: false,
            });
        }
        if checkpoint.config()["_class_name"] == "MiniMaxH3Pipeline" {
            use engine::diffusion::minimax_h3::Pipeline;
            Pipeline::check(checkpoint)?;
            if self.chips.is_some_and(|chips| chips != Pipeline::CHIPS) {
                return Err(LoadError::Unsupported {
                    name: "chips".into(),
                    reason: "MiniMax H3 requires four chips".into(),
                });
            }
            return Ok(Config {
                architecture: Pipeline::CLASS.name,
                size: Pipeline::SIZE,
                class: Pipeline::CLASS,
                chips: Pipeline::CHIPS,
                output: None,
                pipeline: true,
            });
        }
        let model = engine::Decoder::new(checkpoint, self.decoder.clone())?;
        Ok(Config {
            architecture: model.architecture(),
            size: model.size(),
            class: model.class(),
            chips: model.chips(),
            output: Some(model.output()),
            pipeline: false,
        })
    }
    pub fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Model, LoadError> {
        if self.media {
            let model = engine::Encoder::new(checkpoint, self.encoder.clone())?;
            let weights = model.load(device, checkpoint)?;
            return Ok(Model::Encoder(Box::new(Encoder { model, weights })));
        }
        let model = engine::Decoder::new(checkpoint, self.decoder.clone())?;
        let weights = model.load(device, checkpoint)?;
        let config = checkpoint.config();
        let config = config.get("text_config").unwrap_or(config);
        let output_width = match model.output() {
            decoder::Output::Tokens => Some(1),
            decoder::Output::Logits => config["vocab_size"].as_u64(),
            decoder::Output::Hidden => config["hidden_size"].as_u64(),
            decoder::Output::Scores => config["num_labels"].as_u64(),
        }
        .and_then(|width| usize::try_from(width).ok());
        Ok(Model::Decoder(Box::new(Decoder {
            model,
            weights,
            output_width,
        })))
    }
    pub fn prepare_pipeline(
        &self,
        checkpoint: &Checkpoint,
        placement: &Placement,
    ) -> Result<engine::diffusion::minimax_h3::Prepared, LoadError> {
        engine::diffusion::minimax_h3::Prepared::load(checkpoint, placement)
    }
}
pub(crate) enum Model {
    Decoder(Box<Decoder>),
    Encoder(Box<Encoder>),
}
impl Model {
    pub fn decoder(self) -> Option<Box<Decoder>> {
        match self {
            Self::Decoder(model) => Some(model),
            Self::Encoder(_) => None,
        }
    }
}
pub(crate) struct Decoder {
    model: engine::Decoder,
    weights: Weights,
    output_width: Option<usize>,
}
impl Decoder {
    pub fn limits(&self) -> decoder::Limits {
        self.model.limits()
    }
    pub fn chips(&self) -> usize {
        self.model.chips()
    }
    pub fn output(&self) -> decoder::Output {
        self.model.output()
    }
    pub fn output_width(&self) -> Option<usize> {
        self.output_width
    }
    pub async fn forward_tracked(
        &self,
        device: &mut Device,
        cache: &decoder::Cache,
        requests: &[decoder::Request],
        adapters: &[Option<&decoder::Adapter>],
    ) -> io::Result<engine::Submission<decoder::HbmTensor>> {
        self.model
            .forward_tracked(device, &self.weights, cache, requests, adapters)
            .await
    }
}
pub(crate) struct Encoder {
    model: engine::Encoder,
    weights: Weights,
}
impl Encoder {
    pub fn max_rows(&self) -> usize {
        furiosa_opt_models::models::vision_language::gemma4_unified::LargeRows::SIZE
    }
    pub async fn vision_tracked(
        &self,
        device: &mut Device,
        images: &[encoder::Image],
    ) -> io::Result<engine::Submission<Vec<decoder::HbmTensor>>> {
        let rows = self.model.vision(device, &self.weights, images).await?;
        for row in &rows {
            row.buffer.ready().await.map_err(io::Error::other)?;
        }
        Ok(engine::Submission::new(
            rows,
            engine::Completion::new(async { Ok(()) }),
        ))
    }
    pub async fn audio_tracked(
        &self,
        device: &mut Device,
        clips: &[encoder::Audio],
    ) -> io::Result<engine::Submission<Vec<decoder::HbmTensor>>> {
        let rows = self.model.audio(device, &self.weights, clips).await?;
        for row in &rows {
            row.buffer.ready().await.map_err(io::Error::other)?;
        }
        Ok(engine::Submission::new(
            rows,
            engine::Completion::new(async { Ok(()) }),
        ))
    }
}
