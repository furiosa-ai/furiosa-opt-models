use crate::{
    ServeError,
    execution::cache::{CacheNamespace, SequenceCacheLease},
};

use super::instance::DecoderGroupInstance;

impl DecoderGroupInstance {
    /// Probe reusable tokens without exposing cache pages or pool geometry.
    pub fn probe_prefix(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        self.cache
            .probe_prefix(namespace, &tokens[..tokens.len().saturating_sub(1)])
            .max(self.host_prefix_tokens(namespace, tokens))
    }

    /// Reserve one generation lease without reusing a prefix past `max_cached_prefix_tokens`.
    pub fn reserve_sequence_with_prefix_limit(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: impl Into<std::sync::Arc<[u32]>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, ServeError> {
        self.cache.reserve_sequence_with_prefix_limit(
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
