//! Resolve and load concrete media executables with their caller-owned weights.

use crate::topology::ModelTopology;
use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_engine::{Checkpoint, Encoder, Weights, decoder, encoder};
use furiosa_opt_std::prelude::{AxisName, Device};
use std::io;

pub(crate) struct LoadedEncoder {
    pub(crate) model: Encoder,
    pub(crate) weights: Weights,
}

pub struct MediaEncoderLoadPlan {
    checkpoint: Checkpoint,
    options: encoder::Options,
}

impl MediaEncoderLoadPlan {
    /// Resolve the checkpoint's registered encoder before the caller creates a device.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
    ) -> Result<Self, ServeError> {
        let checkpoint = snapshot.open()?;
        let options = encoder::Options::default().chips(topology.chips())?;
        Encoder::new(&checkpoint, options.clone())?;
        Ok(Self {
            checkpoint,
            options,
        })
    }

    /// Load the resolved media encoder onto the caller's group-owned device.
    pub(crate) fn load(self, device: &mut Device) -> Result<Box<LoadedEncoder>, ServeError> {
        let model = Encoder::new(&self.checkpoint, self.options)?;
        let weights = model.load(device, &self.checkpoint)?;
        Ok(Box::new(LoadedEncoder { model, weights }))
    }
}

impl LoadedEncoder {
    pub fn max_rows(&self) -> usize {
        furiosa_opt_models::models::vision_language::gemma4_unified::LargeRows::SIZE
    }
    pub async fn vision_tracked(
        &self,
        device: &mut Device,
        images: &[encoder::Image],
    ) -> io::Result<furiosa_opt_engine::Submission<Vec<decoder::HbmTensor>>> {
        let rows = self.model.vision(device, &self.weights, images).await?;
        for row in &rows {
            row.buffer.ready().await.map_err(io::Error::other)?;
        }
        Ok(furiosa_opt_engine::Submission::new(
            rows,
            furiosa_opt_engine::Completion::new(async { Ok(()) }),
        ))
    }
    pub async fn audio_tracked(
        &self,
        device: &mut Device,
        clips: &[encoder::Audio],
    ) -> io::Result<furiosa_opt_engine::Submission<Vec<decoder::HbmTensor>>> {
        let rows = self.model.audio(device, &self.weights, clips).await?;
        for row in &rows {
            row.buffer.ready().await.map_err(io::Error::other)?;
        }
        Ok(furiosa_opt_engine::Submission::new(
            rows,
            furiosa_opt_engine::Completion::new(async { Ok(()) }),
        ))
    }
}
