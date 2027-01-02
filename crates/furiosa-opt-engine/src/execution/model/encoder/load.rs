//! Resolve and load the public vision and audio roots for one media group.
use crate::{EngineError, checkpoint::CheckpointSnapshot, topology::ModelTopology};
use furiosa_opt_models::{Audio, Checkpoint, Tensor, Vision, encoder, host};
use furiosa_opt_std::prelude::Device;
use std::io;

pub(crate) struct LoadedEncoder {
    vision: Option<Vision>,
    audio: Option<Audio>,
}
pub struct MediaEncoderLoadPlan {
    vision: Option<Vision<host::Storage>>,
    audio: Option<Audio<host::Storage>>,
    spec: encoder::Spec,
}

impl MediaEncoderLoadPlan {
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
    ) -> Result<Self, EngineError> {
        let checkpoint = snapshot.open()?;
        Self::from_checkpoint(
            &checkpoint,
            encoder::Options::default().chips(topology.chips()),
        )
    }
    pub(crate) fn from_checkpoint(
        checkpoint: &Checkpoint,
        options: encoder::Options,
    ) -> Result<Self, EngineError> {
        let vision = Vision::<host::Storage>::new(checkpoint, options.clone());
        let audio = Audio::<host::Storage>::new(checkpoint, options);
        let (vision, audio, spec) = match (vision, audio) {
            (Ok(vision), Ok(audio)) => {
                let spec = *vision.spec();
                (Some(vision), Some(audio), spec)
            }
            (Ok(vision), Err(_)) => {
                let spec = *vision.spec();
                (Some(vision), None, spec)
            }
            (Err(_), Ok(audio)) => {
                let spec = *audio.spec();
                (None, Some(audio), spec)
            }
            (Err(vision_error), Err(audio_error)) => {
                return Err(EngineError::Unsupported(format!(
                    "checkpoint serves neither vision ({vision_error}) nor audio ({audio_error})"
                )));
            }
        };
        Ok(Self {
            vision,
            audio,
            spec,
        })
    }
    pub(crate) fn spec(&self) -> &encoder::Spec {
        &self.spec
    }
    pub(crate) fn load(self, device: &mut Device) -> Result<Box<LoadedEncoder>, EngineError> {
        let vision = self
            .vision
            .map(|model| model.to_host()?.to_device(device))
            .transpose()?;
        let audio = self
            .audio
            .map(|model| model.to_host()?.to_device(device))
            .transpose()?;
        Ok(Box::new(LoadedEncoder { vision, audio }))
    }
}

impl LoadedEncoder {
    pub async fn vision(
        &self,
        device: &mut Device,
        images: &[encoder::Image],
    ) -> io::Result<Vec<Tensor>> {
        let model = self.vision.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "checkpoint has no vision encoder",
            )
        })?;
        let metadata = model
            .metadata(images)
            .map_err(io::Error::other)?
            .to_device(device)
            .await
            .map_err(io::Error::other)?;
        let rows = model
            .forward(device, images, &metadata)
            .map_err(io::Error::other)?;
        for row in &rows {
            row.ready().await.map_err(io::Error::other)?;
        }
        Ok(rows)
    }
    pub async fn audio(
        &self,
        device: &mut Device,
        clips: &[encoder::Clip],
    ) -> io::Result<Vec<Tensor>> {
        let model = self.audio.as_ref().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "checkpoint has no audio encoder",
            )
        })?;
        let rows = model.forward(device, clips).map_err(io::Error::other)?;
        for row in &rows {
            row.ready().await.map_err(io::Error::other)?;
        }
        Ok(rows)
    }
}
