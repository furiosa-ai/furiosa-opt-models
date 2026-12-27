//! The diffusion pipeline implementations, one per size, and the checkpoints each one serves.

use super::{Entry, Implementation, Matcher};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::model::diffusion::minimax_h3;

pub(super) const MINIMAX_H3: &[Implementation] = &[Implementation::diffusion(
    minimax_h3::Pipeline::SIZE,
    minimax_h3::Pipeline::match_checkpoint,
    minimax_h3::Pipeline::CHIPS,
    |source| minimax_h3::Inputs::read(source).map(drop),
)];

impl Implementation {
    /// A diffusion pipeline on `chips` chips whose component documents `check` validates.
    const fn diffusion(
        size: &'static str,
        match_checkpoint: Matcher,
        chips: usize,
        check: fn(&Checkpoint) -> Result<(), Error>,
    ) -> Self {
        Self {
            size,
            match_checkpoint,
            entry: Entry::Diffusion { chips, check },
        }
    }

    /// Select the diffusion pipeline implementation among `implementations` that serves `source`.
    pub(crate) fn choose_diffusion(
        name: &str,
        implementations: &'static [Self],
        source: &Checkpoint,
    ) -> Result<&'static Self, Error> {
        let pipelines: Vec<&'static Self> = implementations
            .iter()
            .filter(|entry| matches!(entry.entry, Entry::Diffusion { .. }))
            .collect();
        if pipelines.is_empty() {
            return Err(Error::Unsupported {
                name: "pipeline".into(),
                reason: "this architecture is not a diffusion pipeline".into(),
            });
        }
        Self::choose_from(name, &pipelines, source).map(|(chosen, _)| chosen)
    }

    /// Validate a pipeline's component documents before any weight is read.
    pub(crate) fn check(&self, source: &Checkpoint) -> Result<(), Error> {
        match self.entry {
            Entry::Diffusion { check, .. } => check(source),
            Entry::Decoder { .. } | Entry::Encoder { .. } => Ok(()),
        }
    }
}
