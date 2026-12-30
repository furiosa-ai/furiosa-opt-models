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
    pub(super) draft: Option<super::draft::NativeDraft>,
    pub(super) host_prefixes: super::offload::HostPrefixes,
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

impl DecoderGroupInstance {
    pub(crate) fn is_ready(&self) -> bool {
        !self.poisoned
            && self.stages.iter().all(|stage| stage.decoder.is_ready())
            && self
                .draft
                .as_ref()
                .is_none_or(super::draft::NativeDraft::ready)
    }
    pub(crate) fn status(&self, group: usize) -> crate::request::ModelGroupStatus {
        let decoder = &self.stages[0].decoder;
        let mut asleep = decoder.asleep();
        if let Some(draft) = &self.draft {
            for tag in draft.asleep() {
                if !asleep.contains(&tag) {
                    asleep.push(tag);
                }
            }
        }
        crate::request::ModelGroupStatus {
            group,
            ready: self.is_ready(),
            asleep,
            adapters: decoder.adapters(),
        }
    }
    pub(crate) fn adapter_slots(&self) -> usize {
        self.stages[0].decoder.adapter_slots()
    }
    pub(crate) fn adapter(
        &mut self,
        name: &str,
    ) -> Result<furiosa_opt_models::decoder::Adapter, crate::ServeError> {
        let decoder = &mut self.stages[0].decoder;
        let adapter = decoder.adapter(name)?;
        let pinned = decoder
            .adapters()
            .into_iter()
            .filter(|adapter| adapter.pinned)
            .map(|adapter| adapter.name)
            .collect::<Vec<_>>();
        if !pinned.iter().any(|pinned| pinned == name) && pinned.len() >= decoder.adapter_slots() {
            return Err(crate::ServeError::Capacity(
                "pinned adapters occupy all native slots".into(),
            ));
        }
        Ok(adapter)
    }
    pub(crate) fn reset_cache(&mut self) -> Result<(), crate::ServeError> {
        self.cache.retire();
        self.host_prefixes.clear();
        let blocks = self.stages[0].decoder.cache_blocks();
        for stage in &mut self.stages {
            stage.decoder.reset_attachment();
        }
        let specs = self
            .stages
            .iter()
            .map(|stage| stage.decoder.cache_spec())
            .collect::<Vec<_>>();
        let layout = super::super::cache_layout::CacheLayout::new(&specs, blocks)?;
        for (index, stage) in self.stages.iter_mut().enumerate() {
            layout.attach_decoder(index, &mut stage.decoder)?;
        }
        self.cache = layout.cache;
        self.poisoned = false;
        Ok(())
    }
    pub(crate) fn sleep(
        &mut self,
        tags: &[crate::request::ResidencyTag],
        level: u8,
    ) -> Result<(), crate::ServeError> {
        for stage in &mut self.stages {
            stage.decoder.sleep(tags, level)?;
        }
        if let Some(draft) = &mut self.draft {
            draft.sleep(tags, level)?;
        }
        Ok(())
    }
    pub(crate) fn wake(
        &mut self,
        model: &crate::ModelConfig,
        snapshot: &crate::execution::CheckpointSnapshot,
        tags: &[crate::request::ResidencyTag],
    ) -> Result<(), crate::ServeError> {
        let had_sleeping_cache = self.stages[0]
            .decoder
            .asleep()
            .contains(&crate::request::ResidencyTag::KvCache);
        let stage = &mut self.stages[0];
        let reread_weights = stage.decoder.wake(
            &mut stage.device,
            snapshot,
            model.decoder_options(self.profile.topology.tensor_parallel()),
            model.enable_sleep_mode,
            tags,
        )?;
        if let Some(draft) = &mut self.draft {
            draft.wake(&mut stage.device, tags)?;
        }
        if (had_sleeping_cache
            && (tags.is_empty() || tags.contains(&crate::request::ResidencyTag::KvCache)))
            || (reread_weights
                && !stage
                    .decoder
                    .asleep()
                    .contains(&crate::request::ResidencyTag::KvCache))
        {
            self.reset_cache()?;
        }
        Ok(())
    }
    pub(crate) fn reload(
        &mut self,
        model: &crate::ModelConfig,
        snapshot: &crate::execution::CheckpointSnapshot,
    ) -> Result<(), crate::ServeError> {
        let stage = &mut self.stages[0];
        stage.decoder.reload(
            &mut stage.device,
            snapshot,
            model.decoder_options(self.profile.topology.tensor_parallel()),
            model.enable_sleep_mode,
        )?;
        if let Some(draft) = &mut self.draft {
            draft.reload(&mut stage.device)?;
        }
        self.reset_cache()
    }
    pub(crate) fn load_adapter(
        &mut self,
        name: String,
        checkpoint: &furiosa_opt_models::Checkpoint,
        capacity: usize,
        pinned: bool,
        replace: bool,
    ) -> Result<(), crate::ServeError> {
        let stage = &mut self.stages[0];
        stage.decoder.load_adapter(
            &mut stage.device,
            name,
            checkpoint,
            capacity,
            pinned,
            replace,
        )?;
        self.reset_cache()
    }
    pub(crate) fn unload_adapter(&mut self, name: &str) -> Result<(), crate::ServeError> {
        self.stages[0].decoder.unload_adapter(name)
    }
    pub(crate) fn pin_adapter(
        &mut self,
        name: &str,
        pinned: bool,
    ) -> Result<(), crate::ServeError> {
        self.stages[0].decoder.pin_adapter(name, pinned)
    }
}
