use crate::execution::cache::PagedCache;
use crate::execution::model::LoadedEncoder as MediaEncoder;
use crate::topology::ModelTopology;
use furiosa_opt_std::prelude::Device;

use crate::placement::ModelStagePlacement;

use super::super::batch::DecoderProfile;
use super::super::decoder::DecoderInstance;

/// Stable topology and task limits for one loaded decoder group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderGroupProfile {
    pub(super) topology: ModelTopology,
    pub(super) decoder: DecoderProfile,
}

impl DecoderGroupProfile {
    /// TP/PP shape loaded by this group.
    pub const fn topology(self) -> ModelTopology {
        self.topology
    }

    /// Decoder task limits and output contract.
    pub const fn decoder(self) -> DecoderProfile {
        self.decoder
    }
}

/// One opaque loaded decoder group with ordered stage and logical cache ownership.
pub struct DecoderGroupInstance {
    pub(super) stages: Vec<DecoderStageInstance>,
    pub(super) cache: PagedCache,
    pub(super) profile: DecoderGroupProfile,
    pub(super) poisoned: bool,
}

/// One pipeline stage owns its model buffers and cache before its device context is dropped.
pub(super) struct DecoderStageInstance {
    pub(super) placement: ModelStagePlacement,
    pub(super) decoder: DecoderInstance,
    pub(super) media_encoder: Option<Box<MediaEncoder>>,
    pub(super) device: Device,
}

impl DecoderGroupInstance {
    /// Return stable topology, context, row, and output limits.
    pub const fn profile(&self) -> DecoderGroupProfile {
        self.profile
    }
}
