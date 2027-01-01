use crate::{
    EngineError,
    execution::cache::{CacheNamespace, SequenceCacheLease},
};

use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Probe reusable tokens without exposing cache pages or pool geometry.
    pub fn probe_prefix(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        self.cache
            .probe_prefix(namespace, tokens)
            .max(self.host_prefix_tokens(namespace, tokens))
    }

    /// Reserve one generation lease without reusing a prefix past `max_cached_prefix_tokens`.
    pub fn reserve_sequence_with_prefix_limit(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: impl Into<std::sync::Arc<[u32]>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, EngineError> {
        self.cache.reserve_sequence_with_prefix_limit(
            namespace,
            prompt_tokens,
            max_cached_prefix_tokens,
        )
    }

    pub(crate) fn reserve_sequence_with_shared_history(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: std::sync::Arc<Vec<u32>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, EngineError> {
        self.cache.reserve_sequence_with_shared_history(
            namespace,
            prompt_tokens,
            max_cached_prefix_tokens,
        )
    }

    /// Retire every logical cache page and poison this group after device work becomes uncertain.
    ///
    /// Poisoning rejects every later step; load a new group before serving more work.
    pub fn retire_cache(&mut self) {
        self.cache.retire();
        self.poisoned = true;
    }
}
