//! Decoder residency and PEFT handles behind the group-owned device.
use super::load::{DecoderInstance, DecoderRoot};
use crate::{
    ServeError,
    execution::CheckpointSnapshot,
    request::{AdapterInfo, ResidencyTag},
};
use furiosa_opt_models::{Tensor, decoder, host};
use furiosa_opt_std::prelude::Device;

pub(crate) struct ResidentDecoder {
    active: Option<DecoderRoot<furiosa_opt_models::device::Dram>>,
    staged: Option<DecoderRoot<host::Dram>>,
    spec: decoder::Spec,
    output: super::super::batch::DecoderOutput,
}
impl ResidentDecoder {
    pub(crate) fn load(
        source: &DecoderRoot<host::Storage>,
        device: &mut Device,
        keep: bool,
    ) -> Result<Self, ServeError> {
        let staged = if keep { Some(source.stage()?) } else { None };
        let active = if let Some(staged) = &staged {
            staged.place(device)?
        } else {
            source.load(device)?
        };
        Ok(Self {
            active: Some(active),
            staged,
            spec: source.spec().clone(),
            output: source.output(),
        })
    }
    pub(crate) fn spec(&self) -> &decoder::Spec {
        &self.spec
    }
    pub(crate) fn output(&self) -> super::super::batch::DecoderOutput {
        self.output
    }
    fn active(&self) -> Result<&DecoderRoot<furiosa_opt_models::device::Dram>, ServeError> {
        self.active
            .as_ref()
            .ok_or_else(|| ServeError::ModelUnavailable("model weights are asleep".into()))
    }
    pub(crate) fn metadata(
        &self,
        sequences: &[decoder::Sequence],
        caches: &[decoder::Cache],
    ) -> Result<decoder::Metadata<host::Dram>, ServeError> {
        self.active()?.metadata(sequences, caches)
    }
    pub(crate) fn forward(
        &self,
        device: &mut Device,
        input: &decoder::Input,
        metadata: &decoder::Metadata,
        caches: &mut [decoder::Cache],
    ) -> Result<Tensor, ServeError> {
        self.active()?.forward(device, input, metadata, caches)
    }
    fn sleep(&mut self, keep: bool) {
        self.active = None;
        if !keep {
            self.staged = None;
        }
    }
    fn wake(
        &mut self,
        source: &DecoderRoot<host::Storage>,
        device: &mut Device,
        keep: bool,
    ) -> Result<(), ServeError> {
        if self.active.is_some() {
            return Ok(());
        }
        if let Some(staged) = &self.staged {
            self.active = Some(staged.place(device)?);
            return Ok(());
        }
        if source.spec() != &self.spec || source.output() != self.output {
            return Err(ServeError::Unsupported(
                "waking checkpoint changes the model specification".into(),
            ));
        }
        let loaded = Self::load(source, device, keep)?;
        *self = loaded;
        Ok(())
    }
    fn reload(
        &mut self,
        source: &DecoderRoot<host::Storage>,
        device: &mut Device,
        keep: bool,
    ) -> Result<(), ServeError> {
        if source.spec() != &self.spec || source.output() != self.output {
            return Err(ServeError::Unsupported(
                "reload requires the served model specification".into(),
            ));
        }
        self.sleep(true);
        let loaded = Self::load(source, device, keep)?;
        *self = loaded;
        Ok(())
    }
}

pub(super) struct LoadedAdapter {
    adapter: decoder::Adapter,
    pinned: bool,
    used: u64,
}

impl DecoderInstance {
    pub(crate) fn is_ready(&self) -> bool {
        self.decoder.model.active.is_some()
            && self.cache.len() == self.limits.cache.len()
            && self.request_cache_id.is_some()
    }
    pub(crate) fn asleep(&self) -> Vec<ResidencyTag> {
        let mut tags = Vec::new();
        if self.decoder.model.active.is_none() {
            tags.push(ResidencyTag::Weights);
        }
        if self.cache.is_empty() {
            tags.push(ResidencyTag::KvCache);
        }
        tags
    }
    pub(crate) fn sleep(&mut self, tags: &[ResidencyTag], level: u8) -> Result<(), ServeError> {
        if !matches!(level, 1 | 2) {
            return Err(ServeError::InvalidRequest(
                "sleep level must be 1 or 2".into(),
            ));
        }
        self.prepared_prefill = None;
        if tags.is_empty() || tags.contains(&ResidencyTag::KvCache) {
            if let Some(cache) = &self.request_cache {
                cache.retire();
            }
            self.request_cache = None;
            self.request_cache_id = None;
            self.cache.clear();
        }
        if tags.is_empty() || tags.contains(&ResidencyTag::Weights) {
            self.decoder.model.sleep(level == 1);
        }
        Ok(())
    }
    pub(crate) fn wake(
        &mut self,
        device: &mut Device,
        snapshot: &CheckpointSnapshot,
        options: decoder::Options,
        keep: bool,
        tags: &[ResidencyTag],
    ) -> Result<bool, ServeError> {
        let mut reread_weights = false;
        if tags.is_empty() || tags.contains(&ResidencyTag::Weights) {
            // A level-1 wake uses its retained weights without reading changed files.
            if self.decoder.model.active.is_none() {
                if let Some(staged) = &self.decoder.model.staged {
                    self.decoder.model.active = Some(staged.place(device)?);
                } else {
                    reread_weights = true;
                    let source = DecoderRoot::selected(
                        &snapshot.open()?,
                        options,
                        Some(self.profile.output()),
                    )?;
                    self.decoder.model.wake(&source, device, keep)?;
                }
            }
        }
        if (tags.is_empty() || tags.contains(&ResidencyTag::KvCache)) && self.cache.is_empty() {
            self.cache = self
                .limits
                .cache
                .iter()
                .map(|spec| decoder::Cache::new(device, spec, self.budget.blocks.get()))
                .collect::<Result<_, _>>()?;
        }
        Ok(reread_weights)
    }
    pub(crate) fn reload(
        &mut self,
        device: &mut Device,
        snapshot: &CheckpointSnapshot,
        options: decoder::Options,
        keep: bool,
    ) -> Result<(), ServeError> {
        let source =
            DecoderRoot::selected(&snapshot.open()?, options, Some(self.profile.output()))?;
        self.decoder.model.reload(&source, device, keep)
    }
    pub(crate) fn reset_attachment(&mut self) {
        self.request_cache_id = None;
        self.request_cache = None;
        self.prepared_prefill = None;
    }
    pub(crate) fn cache_blocks(&self) -> usize {
        self.budget.blocks.get()
    }
    pub(crate) fn adapter_slots(&self) -> usize {
        self.limits.adapters.map_or(0, |limits| limits.slots)
    }
    pub(crate) fn adapters(&self) -> Vec<AdapterInfo> {
        self.adapters
            .iter()
            .map(|(name, adapter)| AdapterInfo {
                name: name.clone(),
                pinned: adapter.pinned,
            })
            .collect()
    }
    pub(crate) fn adapter(&mut self, name: &str) -> Result<decoder::Adapter, ServeError> {
        self.adapter_clock = self
            .adapter_clock
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("adapter recency exhausted".into()))?;
        let loaded = self
            .adapters
            .get_mut(name)
            .ok_or_else(|| ServeError::InvalidRequest(format!("unknown adapter {name:?}")))?;
        loaded.used = self.adapter_clock;
        Ok(loaded.adapter.clone())
    }
    pub(crate) fn load_adapter(
        &mut self,
        device: &mut Device,
        name: String,
        checkpoint: &furiosa_opt_models::Checkpoint,
        capacity: usize,
        pinned: bool,
        replace: bool,
    ) -> Result<(), ServeError> {
        if name.trim().is_empty() || capacity == 0 {
            return Err(ServeError::InvalidRequest(
                "adapter needs a nonempty name and positive enabled capacity".into(),
            ));
        }
        if self.adapters.contains_key(&name) && !replace {
            return Ok(());
        }
        if pinned
            && self
                .adapters
                .iter()
                .filter(|(other, entry)| *other != &name && entry.pinned)
                .count()
                >= self.adapter_slots()
        {
            return Err(ServeError::Capacity(
                "pinned adapters occupy all native slots".into(),
            ));
        }
        let evicted = if !self.adapters.contains_key(&name) && self.adapters.len() >= capacity {
            Some(
                self.adapters
                    .iter()
                    .filter(|(_, entry)| !entry.pinned)
                    .min_by_key(|(_, entry)| entry.used)
                    .map(|(name, _)| name.clone())
                    .ok_or_else(|| ServeError::Capacity("loaded adapters are pinned".into()))?,
            )
        } else {
            None
        };
        let adapter = self
            .decoder
            .model
            .active()?
            .adapter(checkpoint)?
            .to_device(device)?;
        if let Some(evicted) = evicted {
            self.adapters.remove(&evicted);
        }
        self.adapter_clock = self.adapter_clock.saturating_add(1);
        self.adapters.insert(
            name,
            LoadedAdapter {
                adapter,
                pinned,
                used: self.adapter_clock,
            },
        );
        Ok(())
    }
    pub(crate) fn unload_adapter(&mut self, name: &str) -> Result<(), ServeError> {
        self.adapters
            .remove(name)
            .ok_or_else(|| ServeError::InvalidRequest(format!("unknown adapter {name:?}")))?;
        Ok(())
    }
    pub(crate) fn pin_adapter(&mut self, name: &str, pinned: bool) -> Result<(), ServeError> {
        if pinned
            && self
                .adapters
                .iter()
                .filter(|(other, entry)| other.as_str() != name && entry.pinned)
                .count()
                >= self.adapter_slots()
        {
            return Err(ServeError::Capacity(
                "pinned adapters occupy all native slots".into(),
            ));
        }
        self.adapters
            .get_mut(name)
            .ok_or_else(|| ServeError::InvalidRequest(format!("unknown adapter {name:?}")))?
            .pinned = pinned;
        Ok(())
    }
}

impl DecoderInstance {
    pub(crate) fn missing_pages(
        &self,
        batch: &super::super::batch::DecoderBatch,
    ) -> Result<Vec<usize>, ServeError> {
        let cache = self
            .request_cache
            .as_ref()
            .ok_or_else(|| ServeError::ModelUnavailable("KV cache is asleep".into()))?;
        let mut missing = vec![
            0;
            batch
                .calls
                .first()
                .map_or(0, |call| call.lease.page_counts().len())
        ];
        for call in &batch.calls {
            let counts = call.lease.page_counts();
            for (pool, total) in missing.iter_mut().enumerate() {
                let (block, _) = cache.pool_layout(pool)?;
                let end = call
                    .input_start
                    .checked_add(call.token_ids.len())
                    .ok_or_else(|| ServeError::Capacity("cache extent overflows".into()))?;
                *total += end.div_ceil(block).saturating_sub(counts[pool]);
            }
        }
        Ok(missing)
    }
    pub(crate) async fn backup_prefix(
        &self,
        device: &mut Device,
        pages: &crate::execution::cache::RequestPages,
        tokens: usize,
    ) -> Result<Vec<Vec<furiosa_opt_models::Tensor<host::Dram>>>, ServeError> {
        let logical = self
            .request_cache
            .as_ref()
            .ok_or_else(|| ServeError::ModelUnavailable("KV cache is asleep".into()))?;
        let tables = self.rows_for_tokens(logical, pages, tokens)?;
        let mut layers = Vec::new();
        for (cache, blocks) in self.cache.iter().zip(tables) {
            for layer in cache.layers() {
                let mut copied = Vec::new();
                for block in &blocks {
                    copied.push(
                        layer
                            .slice(*block as usize..*block as usize + 1)?
                            .to_host(device)
                            .await?,
                    );
                }
                layers.push(copied);
            }
        }
        Ok(layers)
    }
    pub(crate) async fn restore_prefix(
        &self,
        device: &mut Device,
        pages: &crate::execution::cache::RequestPages,
        tokens: usize,
        layers: &[Vec<furiosa_opt_models::Tensor<host::Dram>>],
    ) -> Result<(), ServeError> {
        let logical = self
            .request_cache
            .as_ref()
            .ok_or_else(|| ServeError::ModelUnavailable("KV cache is asleep".into()))?;
        let tables = self.rows_for_tokens(logical, pages, tokens)?;
        let mut saved = layers.iter();
        for (cache, blocks) in self.cache.iter().zip(tables) {
            for layer in cache.layers() {
                let saved = saved.next().ok_or_else(|| {
                    ServeError::Internal("host prefix lacks a cache layer".into())
                })?;
                if saved.len() < blocks.len() {
                    return Err(ServeError::Internal("host prefix lacks cache pages".into()));
                }
                for (&block, host) in blocks.iter().zip(saved) {
                    let mut destination = layer.slice(block as usize..block as usize + 1)?;
                    host.to_device(device).output(&mut destination).await?;
                }
            }
        }
        Ok(())
    }
    pub(crate) fn prefix_bytes(&self, tokens: usize) -> Result<usize, ServeError> {
        self.limits.cache.iter().try_fold(0usize, |total, spec| {
            let decoder::cache::Spec::Paged { block_size, .. } = spec else {
                return Err(ServeError::Unsupported(
                    "host prefixes require paged caches".into(),
                ));
            };
            spec.total_entry_bytes()
                .checked_mul(tokens.div_ceil(*block_size))
                .and_then(|bytes| total.checked_add(bytes))
                .ok_or_else(|| ServeError::Capacity("host prefix size overflows".into()))
        })
    }
}
