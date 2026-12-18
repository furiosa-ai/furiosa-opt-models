use crate::execution::cache::PagedCache;
use crate::topology::ModelTopology;
use furiosa_opt_std::prelude::Device;

use super::super::batch::DecoderProfile;
use super::super::decoder::DecoderInstance;

/// Stable topology and task limits for one loaded decoder group.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecoderGroupProfile {
    pub(super) topology: ModelTopology,
    pub(super) decoder: DecoderProfile,
}

impl DecoderGroupProfile {
    /// Single-chip decoder topology loaded by this group.
    pub const fn topology(self) -> ModelTopology {
        self.topology
    }

    /// Decoder task limits and output contract.
    pub const fn decoder(self) -> DecoderProfile {
        self.decoder
    }
}

/// One loaded single-chip decoder group with logical cache ownership.
pub struct DecoderGroupInstance {
    pub(super) stages: Vec<DecoderStageInstance>,
    pub(super) cache: PagedCache,
    pub(super) profile: DecoderGroupProfile,
    pub(super) poisoned: bool,
}

/// A decoder owns its model buffers and cache before its device context is dropped.
pub(super) struct DecoderStageInstance {
    pub(super) decoder: DecoderInstance,
    pub(super) device: Device,
}

impl DecoderGroupInstance {
    /// Return stable topology, context, row, and output limits.
    pub const fn profile(&self) -> DecoderGroupProfile {
        self.profile
    }
}
