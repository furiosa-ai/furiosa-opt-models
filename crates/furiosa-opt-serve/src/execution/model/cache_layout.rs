use crate::{
    ServeError,
    execution::cache::{PagedCache, PagedPoolConfig},
};
use furiosa_opt_models::decoder;

use super::decoder::DecoderInstance;

/// Logical page pools and local-to-group pool maps for one decoder group.
pub(super) struct CacheLayout {
    pub(super) cache: PagedCache,
    decoder_pool_indexes: Vec<Vec<usize>>,
}

impl CacheLayout {
    /// Share logical page IDs across decoder pools with the same token block size.
    ///
    /// A token sequence owns one block table per distinct token geometry. Each decoder still
    /// allocates its own physical cache pages with its own byte stride.
    pub(super) fn new(
        decoders: &[&[decoder::cache::Spec]],
        blocks: usize,
    ) -> Result<Self, ServeError> {
        let mut block_tokens = Vec::new();
        let mut pools = Vec::new();
        let mut decoder_pool_indexes = Vec::with_capacity(decoders.len());
        for spec in decoders {
            if spec.is_empty() {
                return Err(ServeError::Config("decoder has no cache pools".into()));
            }
            let mut indexes = Vec::with_capacity(spec.len());
            for pool in *spec {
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
                indexes.push(index);
            }
            decoder_pool_indexes.push(indexes);
        }
        let cache = PagedCache::new(pools)?;
        Ok(Self {
            cache,
            decoder_pool_indexes,
        })
    }

    /// Bind one loaded decoder's local physical pools to this group's page tables.
    pub(super) fn attach_decoder(
        &self,
        decoder_index: usize,
        decoder: &mut DecoderInstance,
    ) -> Result<(), ServeError> {
        let indexes = self
            .decoder_pool_indexes
            .get(decoder_index)
            .cloned()
            .ok_or_else(|| {
                ServeError::Internal(format!(
                    "missing logical cache pools for decoder {decoder_index}"
                ))
            })?;
        decoder.attach_request_cache(&self.cache, indexes)
    }
}
