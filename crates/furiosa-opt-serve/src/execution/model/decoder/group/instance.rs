use crate::execution::cache::{LlmdEventPublisher, PagedCache, PrefixEventJournal};
use crate::topology::ModelTopology;
use furiosa_opt_std::prelude::Device;

use super::super::DecoderInstance;
use super::super::batch::DecoderProfile;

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
    // Both roots release their device tensors before the shared target device.
    pub(super) decoder: DecoderInstance,
    pub(super) draft: Option<super::draft::NativeDraft>,
    pub(super) device: Device,
    pub(super) cache: PagedCache,
    pub(super) kv_event_publisher: Option<LlmdEventPublisher>,
    pub(super) prefix_events: Option<std::sync::Arc<PrefixEventJournal>>,
    pub(super) prefix_block_size_tokens: Option<usize>,
    pub(super) profile: DecoderGroupProfile,
    pub(super) poisoned: bool,
    pub(super) host_prefixes: super::offload::HostPrefixes,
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
            && self.decoder.is_ready()
            && self
                .draft
                .as_ref()
                .is_none_or(super::draft::NativeDraft::ready)
    }
    pub(crate) fn status(&self, group: usize) -> crate::request::ModelGroupStatus {
        let decoder = &self.decoder;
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
        self.decoder.adapter_slots()
    }
    pub(crate) fn prefix_block_size_tokens(&self) -> Option<usize> {
        self.prefix_block_size_tokens
    }
    pub(crate) fn adapter(
        &mut self,
        name: &str,
    ) -> Result<furiosa_opt_models::decoder::Adapter, crate::ServeError> {
        let decoder = &mut self.decoder;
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
        let blocks = self.decoder.cache_blocks();
        self.decoder.reset_attachment();
        let layout = match &self.prefix_events {
            Some(events) => super::super::cache_layout::CacheLayout::new_with_events(
                self.decoder.cache_spec(),
                blocks,
                events.clone(),
            )?,
            None => {
                super::super::cache_layout::CacheLayout::new(self.decoder.cache_spec(), blocks)?
            }
        };
        layout.attach_decoder(&mut self.decoder)?;
        self.cache = layout.cache;
        if let Some(publisher) = &self.kv_event_publisher {
            publisher.replace_cache(self.cache.clone());
        }
        self.poisoned = false;
        Ok(())
    }
    pub(crate) fn sleep(
        &mut self,
        tags: &[crate::request::ResidencyTag],
        level: u8,
    ) -> Result<(), crate::ServeError> {
        self.decoder.sleep(tags, level)?;
        if let Some(draft) = &mut self.draft {
            draft.sleep(tags, level)?;
        }
        Ok(())
    }
    pub(crate) fn wake(
        &mut self,
        model: &crate::ModelConfig,
        snapshot: &crate::checkpoint::CheckpointSnapshot,
        tags: &[crate::request::ResidencyTag],
    ) -> Result<(), crate::ServeError> {
        let had_sleeping_cache = self
            .decoder
            .asleep()
            .contains(&crate::request::ResidencyTag::KvCache);
        let reread_weights = self.decoder.wake(
            &mut self.device,
            snapshot,
            model.decoder_options(self.profile.topology.tensor_parallel()),
            model.enable_sleep_mode,
            tags,
        )?;
        if let Some(draft) = &mut self.draft {
            draft.wake(&mut self.device, tags)?;
        }
        if (had_sleeping_cache
            && (tags.is_empty() || tags.contains(&crate::request::ResidencyTag::KvCache)))
            || (reread_weights
                && !self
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
        snapshot: &crate::checkpoint::CheckpointSnapshot,
    ) -> Result<(), crate::ServeError> {
        self.decoder.reload(
            &mut self.device,
            snapshot,
            model.decoder_options(self.profile.topology.tensor_parallel()),
            model.enable_sleep_mode,
        )?;
        if let Some(draft) = &mut self.draft {
            draft.reload(&mut self.device)?;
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
        self.decoder.load_adapter(
            &mut self.device,
            name,
            checkpoint,
            capacity,
            pinned,
            replace,
        )?;
        self.reset_cache()
    }
    pub(crate) fn unload_adapter(&mut self, name: &str) -> Result<(), crate::ServeError> {
        self.decoder.unload_adapter(name)
    }
    pub(crate) fn pin_adapter(
        &mut self,
        name: &str,
        pinned: bool,
    ) -> Result<(), crate::ServeError> {
        self.decoder.pin_adapter(name, pinned)
    }
}
