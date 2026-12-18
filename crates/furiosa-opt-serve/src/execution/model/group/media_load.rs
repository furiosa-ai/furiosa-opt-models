use crate::engine_adapter::Encoder as MediaEncoder;
use crate::engine_adapter::LoadOptions;
use crate::topology::ModelTopology;
use crate::{ServeError, execution::CheckpointSnapshot};
use furiosa_opt_engine::Checkpoint;
use furiosa_opt_std::prelude::Device;

/// A checkpoint and topology validated for loading its native media encoder onto a group device.
pub struct MediaEncoderLoadPlan {
    checkpoint: Checkpoint,
    options: LoadOptions,
}

impl MediaEncoderLoadPlan {
    /// Resolve the checkpoint's registered encoder before the caller creates a device.
    pub fn resolve(
        snapshot: &CheckpointSnapshot,
        topology: ModelTopology,
    ) -> Result<Self, ServeError> {
        let checkpoint = snapshot.open()?;
        let options = LoadOptions::new().chips(topology.chips())?.encoder();
        let config = options.parse(&checkpoint)?;
        if config.is_pipeline() || config.output().is_some() {
            return Err(ServeError::Unsupported(
                "selected engine implementation is not a media encoder".into(),
            ));
        }
        Ok(Self {
            checkpoint,
            options,
        })
    }

    /// Load the resolved media encoder onto the caller's group-owned device.
    pub fn load(self, device: &mut Device) -> Result<Box<MediaEncoder>, ServeError> {
        match self.options.load(device, &self.checkpoint)? {
            crate::engine_adapter::Model::Encoder(encoder) => Ok(encoder),
            _ => Err(ServeError::Internal(
                "resolved media encoder implementation loaded a non-encoder".into(),
            )),
        }
    }
}
