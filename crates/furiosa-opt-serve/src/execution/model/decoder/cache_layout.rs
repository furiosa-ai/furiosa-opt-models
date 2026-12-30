use crate::{
    ServeError,
    execution::cache::{PagedCache, PagedPoolConfig, PrefixEventJournal},
};
use furiosa_opt_models::decoder;
use std::sync::Arc;

use super::DecoderInstance;

/// Logical page pools and local pool bindings for one decoder.
pub(super) struct CacheLayout {
    pub(super) cache: PagedCache,
    pool_indexes: Vec<usize>,
}

impl CacheLayout {
    /// Share logical page IDs across decoder pools with the same token block size.
    ///
    /// A token sequence owns one block table per distinct token geometry; native caches retain
    /// their own physical pages and byte strides.
    pub(super) fn new(spec: &[decoder::cache::Spec], blocks: usize) -> Result<Self, ServeError> {
        Self::new_inner(spec, blocks, None)
    }

    pub(super) fn new_with_events(
        spec: &[decoder::cache::Spec],
        blocks: usize,
        events: Arc<PrefixEventJournal>,
    ) -> Result<Self, ServeError> {
        Self::new_inner(spec, blocks, Some(events))
    }

    fn new_inner(
        spec: &[decoder::cache::Spec],
        blocks: usize,
        events: Option<Arc<PrefixEventJournal>>,
    ) -> Result<Self, ServeError> {
        let mut block_tokens = Vec::new();
        let mut pools = Vec::new();
        if spec.is_empty() {
            return Err(ServeError::Config("decoder has no cache pools".into()));
        }
        let mut pool_indexes = Vec::with_capacity(spec.len());
        for pool in spec {
            let decoder::cache::Spec::Paged { block_size, .. } = pool else {
                return Err(ServeError::Unsupported(
                    "decoder requires paged caches".into(),
                ));
            };
            let index = match block_tokens
                .iter()
                .position(|&tokens| tokens == *block_size)
            {
                Some(index) => index,
                None => {
                    let index = pools.len();
                    block_tokens.push(*block_size);
                    pools.push(PagedPoolConfig::new(*block_size, blocks)?);
                    index
                }
            };
            pool_indexes.push(index);
        }
        let cache = match events {
            Some(events) => PagedCache::new_with_event_journal(pools, events)?,
            None => PagedCache::new(pools)?,
        };
        Ok(Self {
            cache,
            pool_indexes,
        })
    }

    /// Bind one loaded decoder's local physical pools to this group's page tables.
    pub(super) fn attach_decoder(&self, decoder: &mut DecoderInstance) -> Result<(), ServeError> {
        decoder.attach_request_cache(&self.cache, self.pool_indexes.clone())
    }
}
