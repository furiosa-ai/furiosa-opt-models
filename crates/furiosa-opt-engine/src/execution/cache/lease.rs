use std::sync::{Arc, Mutex, Weak};

use super::{CacheNamespace, EngineError, PagedCache, PagedCacheInner, pool::PageRef};

#[derive(Debug)]
pub(super) enum PromptTokens {
    Slice(Arc<[u32]>),
    SharedHistory(Arc<Vec<u32>>),
}

impl PromptTokens {
    pub(super) fn as_slice(&self) -> &[u32] {
        match self {
            Self::Slice(tokens) => tokens.as_ref(),
            Self::SharedHistory(tokens) => tokens.as_slice(),
        }
    }
}

/// Request-owned page references managed by one [`PagedCache`].
#[derive(Debug)]
pub struct RequestPages {
    pub(super) cache: Weak<Mutex<PagedCacheInner>>,
    pub(super) by_pool: Vec<Vec<PageRef>>,
}

impl RequestPages {
    /// Return current page counts in cache-spec pool order.
    pub fn counts_by_pool(&self) -> Vec<usize> {
        self.by_pool.iter().map(Vec::len).collect()
    }

    /// Return the number of cache pools represented by this request.
    pub(super) fn pool_count(&self) -> usize {
        self.by_pool.len()
    }
}

impl Drop for RequestPages {
    fn drop(&mut self) {
        if self.by_pool.iter().all(Vec::is_empty) {
            return;
        }
        let Some(cache) = self.cache.upgrade() else {
            return;
        };
        if let Ok(mut cache) = cache.lock() {
            cache.release_pages(std::mem::take(&mut self.by_pool).into_iter().flatten());
        }
    }
}

/// Longest cached prompt prefix plus request-owned references to its pages.
#[derive(Debug)]
pub struct PrefixReuse {
    pub(super) tokens: usize,
    pub(super) pages: RequestPages,
}

/// One sequence's logical KV ownership and committed token position.
///
/// The lease keeps prefix pages pinned until the sequence ends. Only opt-models execution can
/// advance `committed_tokens`; callers can inspect progress and move the lease, never page IDs.
#[derive(Debug)]
pub struct SequenceCacheLease {
    pub(super) id: u64,
    pub(super) cache: PagedCache,
    pub(super) namespace: Option<CacheNamespace>,
    pub(super) prompt_tokens: Option<PromptTokens>,
    pub(super) pages: RequestPages,
    pub(super) committed_tokens: usize,
    pub(super) cached_prefix_tokens: usize,
    pub(super) prompt_indexed: bool,
}

impl SequenceCacheLease {
    /// Unique identity used to reject duplicate sequence entries in one decoder batch.
    pub const fn id(&self) -> u64 {
        self.id
    }

    /// Number of KV positions committed after fully completed model calls.
    pub const fn committed_tokens(&self) -> usize {
        self.committed_tokens
    }

    /// Number of prompt positions reused from the prefix cache at admission.
    pub const fn cached_prefix_tokens(&self) -> usize {
        self.cached_prefix_tokens
    }

    pub(crate) fn belongs_to(&self, cache: &PagedCache) -> bool {
        self.cache.same_cache(cache)
    }

    /// Validate the exact prompt slice or next decode append before reserving cache pages.
    pub(crate) fn validate_append(
        &self,
        start: usize,
        token_ids: &[u32],
    ) -> Result<(), EngineError> {
        if token_ids.is_empty() || start != self.committed_tokens {
            return Err(EngineError::InvalidRequest(
                "decoder append must be non-empty and start at committed KV position".into(),
            ));
        }
        let end = start
            .checked_add(token_ids.len())
            .ok_or_else(|| EngineError::InvalidRequest("decoder append extent overflows".into()))?;
        if let Some(prompt) = &self.prompt_tokens
            && start < prompt.as_slice().len()
            && (end > prompt.as_slice().len() || prompt.as_slice()[start..end] != *token_ids)
        {
            return Err(EngineError::InvalidRequest(
                "prefill append must match the lease's prompt slice".into(),
            ));
        }
        Ok(())
    }

    /// Reserve cache capacity for one exact token append without advancing committed position.
    pub fn reserve_append(&mut self, start: usize, token_ids: &[u32]) -> Result<(), EngineError> {
        self.validate_append(start, token_ids)?;
        let token_count = start
            .checked_add(token_ids.len())
            .ok_or_else(|| EngineError::InvalidRequest("decoder append extent overflows".into()))?;
        self.reserve_through(token_count)
    }

    /// Reserve all cache pools through an absolute token extent before device submission.
    pub(crate) fn reserve_through(&mut self, token_count: usize) -> Result<(), EngineError> {
        self.cache.grow_for_tokens(&mut self.pages, token_count)
    }

    /// Commit one append only after its tracked device completion has ended successfully.
    pub(crate) fn commit_append(
        &mut self,
        start: usize,
        token_count: usize,
    ) -> Result<(), EngineError> {
        if start != self.committed_tokens || token_count == 0 {
            return Err(EngineError::Internal(
                "completed KV append does not start at the committed token position".into(),
            ));
        }
        let committed = start
            .checked_add(token_count)
            .ok_or_else(|| EngineError::Internal("committed KV position overflows".into()))?;
        self.committed_tokens = committed;
        if !self.prompt_indexed
            && let Some(prompt) = self
                .prompt_tokens
                .as_ref()
                .filter(|prompt| committed >= prompt.as_slice().len())
        {
            if let Some(namespace) = &self.namespace {
                self.cache
                    .insert_prompt_prefix(namespace, prompt.as_slice(), &self.pages)?;
            }
            self.prompt_indexed = true;
        }
        Ok(())
    }

    pub(crate) fn restored_prefix(&mut self, tokens: usize) -> Result<(), EngineError> {
        if tokens < self.committed_tokens
            || self
                .prompt_tokens
                .as_ref()
                .is_none_or(|prompt| tokens >= prompt.as_slice().len())
        {
            return Err(EngineError::Internal(
                "restored prefix must leave a prompt token".into(),
            ));
        }
        self.committed_tokens = tokens;
        self.cached_prefix_tokens = tokens;
        Ok(())
    }

    pub(crate) fn request_pages(&self) -> &RequestPages {
        &self.pages
    }

    pub(crate) fn request_pages_mut(&mut self) -> &mut RequestPages {
        &mut self.pages
    }

    pub(crate) fn page_counts(&self) -> Vec<usize> {
        self.pages.counts_by_pool()
    }

    pub(crate) fn rollback_growth(&mut self, page_counts: &[usize]) -> Result<(), EngineError> {
        self.cache
            .rollback_request_growth(&mut self.pages, page_counts)
    }
}

impl PrefixReuse {
    /// Return number of reusable prompt tokens.
    pub fn tokens(&self) -> usize {
        self.tokens
    }

    /// Take ownership of the retained request pages.
    pub fn into_pages(self) -> RequestPages {
        self.pages
    }
}
