mod lease;
mod pool;
mod prefix;

use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use lease::PromptTokens;
pub use lease::{PrefixReuse, RequestPages, SequenceCacheLease};
use pool::{BlockPool, PageRef, PoolId};
use prefix::{PrefixHit, PrefixIndex};

use crate::EngineError;

static NEXT_SEQUENCE_LEASE_ID: AtomicU64 = AtomicU64::new(1);
static KV_CACHE_CAPACITY_BLOCKS: AtomicU64 = AtomicU64::new(0);
static KV_CACHE_RESIDENT_BLOCKS: AtomicU64 = AtomicU64::new(0);

fn add_metric_blocks(total: &AtomicU64, count: usize) {
    let count = u64::try_from(count).unwrap_or(u64::MAX);
    let _ = total.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_add(count))
    });
}

fn subtract_metric_blocks(total: &AtomicU64, count: usize) {
    let count = u64::try_from(count).unwrap_or(u64::MAX);
    let _ = total.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
        Some(current.saturating_sub(count))
    });
}

/// Refresh process-wide live KV block gauges before a metrics scrape.
pub fn record_kv_cache_occupancy() {
    metrics::gauge!("opt_engine_kv_cache_blocks_capacity")
        .set(KV_CACHE_CAPACITY_BLOCKS.load(Ordering::Relaxed) as f64);
    metrics::gauge!("opt_engine_kv_cache_blocks_resident")
        .set(KV_CACHE_RESIDENT_BLOCKS.load(Ordering::Relaxed) as f64);
}

fn next_sequence_lease_id() -> Result<u64, EngineError> {
    NEXT_SEQUENCE_LEASE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| EngineError::Internal("sequence-cache lease ID space exhausted".into()))
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CacheNamespace {
    scope: String,
}

impl CacheNamespace {
    /// Construct the stable model/runtime key that isolates a cache's token prefixes.
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            scope: value.into(),
        }
    }
}

/// Token geometry and page capacity for one decoder cache pool.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PagedPoolConfig {
    block_tokens: usize,
    capacity: usize,
}

impl PagedPoolConfig {
    /// Construct a cache-pool configuration with positive page size and capacity.
    pub fn new(block_tokens: usize, capacity: usize) -> Result<Self, EngineError> {
        if block_tokens == 0 || capacity == 0 {
            return Err(EngineError::Config(
                "paged cache block size and capacity must be positive".into(),
            ));
        }
        Ok(Self {
            block_tokens,
            capacity,
        })
    }
}

/// Logical page ownership and prefix caching for one decoder cache geometry.
#[derive(Clone, Debug)]
pub struct PagedCache {
    inner: Arc<Mutex<PagedCacheInner>>,
}

#[derive(Debug)]
struct PagedCacheInner {
    pools: BTreeMap<PoolId, BlockPool>,
    block_tokens: Vec<usize>,
    prefix_index: Option<PrefixIndex>,
}

impl PagedCache {
    /// Create logical pools and enable prefix reuse when one aligned quantum fits every pool.
    pub fn new(pool_configs: Vec<PagedPoolConfig>) -> Result<Self, EngineError> {
        if pool_configs.is_empty() {
            return Err(EngineError::Config(
                "paged cache must contain at least one pool".into(),
            ));
        }
        let prefix_index = PrefixIndex::for_pools(&pool_configs);
        let block_tokens = pool_configs
            .iter()
            .map(|config| config.block_tokens)
            .collect();
        let pools = pool_configs
            .into_iter()
            .enumerate()
            .map(|(index, config)| {
                let id =
                    PoolId(u32::try_from(index).map_err(|_| {
                        EngineError::Config("paged cache has too many pools".into())
                    })?);
                Ok((id, BlockPool::new(id, config.capacity)?))
            })
            .collect::<Result<BTreeMap<_, _>, EngineError>>()?;
        let capacity = pools
            .values()
            .fold(0usize, |total, pool| total.saturating_add(pool.capacity()));
        add_metric_blocks(&KV_CACHE_CAPACITY_BLOCKS, capacity);
        Ok(Self {
            inner: Arc::new(Mutex::new(PagedCacheInner {
                pools,
                block_tokens,
                prefix_index,
            })),
        })
    }

    /// Compare the shared cache allocation used to reject foreign leases and pages.
    pub(super) fn same_cache(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    /// Copy only the decoder's required block IDs for one pool after checking cache ownership.
    pub(super) fn request_blocks(
        &self,
        pages: &RequestPages,
        pool_index: usize,
        required: usize,
    ) -> Result<Vec<u32>, EngineError> {
        self.check_owner(pages)?;
        let pool_pages = pages.by_pool.get(pool_index).ok_or_else(|| {
            EngineError::InvalidRequest("request page table does not match cache pools".into())
        })?;
        if pool_pages.len() < required {
            return Err(EngineError::Capacity(
                "request page table cannot hold the decoder context".into(),
            ));
        }
        Ok(pool_pages
            .iter()
            .take(required)
            .map(|page| page.block)
            .collect())
    }

    /// Return free block count for one cache-spec pool.
    pub fn available(&self, pool_index: usize) -> Result<usize, EngineError> {
        let cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| EngineError::Config("KV pool index exceeds u32".into()))?,
        );
        cache
            .pools
            .get(&id)
            .map(BlockPool::available)
            .ok_or_else(|| EngineError::Config(format!("unknown KV pool {pool_index}")))
    }

    /// Return one pool's token block size and page capacity for a stage-local cache binding.
    pub(super) fn pool_layout(&self, pool_index: usize) -> Result<(usize, usize), EngineError> {
        let cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let block_tokens = *cache
            .block_tokens
            .get(pool_index)
            .ok_or_else(|| EngineError::Config(format!("unknown KV pool {pool_index}")))?;
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| EngineError::Config("KV pool index exceeds u32".into()))?,
        );
        let capacity = cache
            .pools
            .get(&id)
            .map(|pool| pool.capacity())
            .ok_or_else(|| EngineError::Config(format!("unknown KV pool {pool_index}")))?;
        Ok((block_tokens, capacity))
    }

    /// Probe a complete common prefix without changing cache recency or page ownership.
    pub fn probe_prefix(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|cache| {
                cache
                    .prefix_index
                    .as_ref()
                    .map(|index| index.probe_prefix(namespace, tokens))
            })
            .unwrap_or(0)
    }

    /// Reuse a matching prefix only through `max_tokens`, retaining its pages for one request.
    pub fn acquire_prefix_up_to(
        &self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        max_tokens: usize,
    ) -> Result<PrefixReuse, EngineError> {
        self.acquire_prefix_inner(namespace, tokens, max_tokens, true)
    }

    fn acquire_prefix_inner(
        &self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        max_tokens: usize,
        record: bool,
    ) -> Result<PrefixReuse, EngineError> {
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let (hit, pages_per_quantum) = match &mut cache.prefix_index {
            Some(index) => (
                index.longest_prefix_up_to(namespace, tokens, max_tokens),
                index.pages_per_quantum(),
            ),
            None => (
                PrefixHit {
                    tokens: 0,
                    pages_by_quantum: Vec::new(),
                },
                0,
            ),
        };
        if record {
            metrics::counter!(
                "opt_engine_kv_cache_prefix_lookups_total",
                "result" => if hit.tokens == 0 { "miss" } else { "hit" }
            )
            .increment(1);
            metrics::counter!("opt_engine_kv_cache_prefix_hit_tokens_total")
                .increment(u64::try_from(hit.tokens).unwrap_or(u64::MAX));
        }
        let mut by_pool = vec![Vec::new(); cache.pools.len()];
        let mut retained = Vec::new();
        for quantum in hit.pages_by_quantum {
            if quantum.len() != pages_per_quantum {
                cache.release_pages(retained.iter().copied());
                return Err(EngineError::Internal(
                    "prefix index returned an incomplete cache quantum".into(),
                ));
            }
            for page in quantum {
                let pool_index = page.pool.0 as usize;
                let Some(pool) = cache.pools.get_mut(&page.pool) else {
                    cache.release_pages(retained.iter().copied());
                    return Err(EngineError::Internal(
                        "prefix index returned an unknown KV pool".into(),
                    ));
                };
                if let Err(error) = pool.retain_request(page) {
                    cache.release_pages(retained.iter().copied());
                    return Err(error);
                }
                retained.push(page);
                by_pool[pool_index].push(page);
            }
        }
        Ok(PrefixReuse {
            tokens: hit.tokens,
            pages: RequestPages {
                cache: Arc::downgrade(&self.inner),
                by_pool,
            },
        })
    }

    pub(crate) fn prefix_quantum(&self) -> usize {
        self.inner
            .lock()
            .ok()
            .and_then(|cache| cache.prefix_index.as_ref().map(|index| index.quantum))
            .unwrap_or(1)
    }
    pub(crate) fn oldest_prefix(
        &self,
    ) -> Result<Option<(CacheNamespace, Vec<u32>, RequestPages)>, EngineError> {
        let candidate = {
            let cache = self
                .inner
                .lock()
                .map_err(|_| EngineError::Internal("paged-cache lock poisoned".into()))?;
            cache
                .prefix_index
                .as_ref()
                .and_then(|index| index.backup_candidate(&cache.pools))
        };
        let Some((namespace, tokens)) = candidate else {
            return Ok(None);
        };
        let mut query = tokens.clone();
        query.push(0);
        let reuse = self.acquire_prefix_inner(&namespace, &query, tokens.len(), false)?;
        if reuse.tokens != tokens.len() {
            return Ok(None);
        }
        Ok(Some((namespace, tokens, reuse.pages)))
    }
    pub(crate) fn evict_unused_prefix(&self) -> Result<bool, EngineError> {
        self.inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock poisoned".into()))?
            .evict_lru_prefix()
    }

    /// Allocate pages for a token extent, evicting unused prefix leaves under pressure.
    pub fn allocate_for_tokens(&self, token_count: usize) -> Result<RequestPages, EngineError> {
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let counts_by_pool = cache.required_counts(token_count);
        let mut pages = RequestPages {
            cache: Arc::downgrade(&self.inner),
            by_pool: vec![Vec::new(); cache.pool_count()],
        };
        cache.grow_request(&mut pages, &counts_by_pool)?;
        Ok(pages)
    }

    /// Reserve one generation sequence, reusing only a prefix that leaves one prompt token to run.
    pub fn reserve_sequence(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: impl Into<Arc<[u32]>>,
    ) -> Result<SequenceCacheLease, EngineError> {
        self.reserve_sequence_with_prefix_limit(namespace, prompt_tokens, usize::MAX)
    }

    /// Reserve one generation sequence while capping prefix reuse at a safe prompt boundary.
    pub fn reserve_sequence_with_prefix_limit(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: impl Into<Arc<[u32]>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, EngineError> {
        self.reserve_sequence_with_prompt_tokens(
            namespace,
            PromptTokens::Slice(prompt_tokens.into()),
            max_cached_prefix_tokens,
        )
    }

    /// Reserve a draft lease over the sequence's shared, appendable target history.
    pub(crate) fn reserve_sequence_with_shared_history(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: Arc<Vec<u32>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, EngineError> {
        self.reserve_sequence_with_prompt_tokens(
            namespace,
            PromptTokens::SharedHistory(prompt_tokens),
            max_cached_prefix_tokens,
        )
    }

    fn reserve_sequence_with_prompt_tokens(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: PromptTokens,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, EngineError> {
        if prompt_tokens.as_slice().is_empty() {
            return Err(EngineError::InvalidRequest(
                "a sequence-cache lease requires a non-empty prompt".into(),
            ));
        }
        // PrefixIndex leaves the final prompt position uncached so its next token is computed here.
        let prefix = self.acquire_prefix_up_to(
            &namespace,
            prompt_tokens.as_slice(),
            max_cached_prefix_tokens,
        )?;
        let cached_prefix_tokens = prefix.tokens();
        let pages = prefix.into_pages();
        Ok(SequenceCacheLease {
            id: next_sequence_lease_id()?,
            cache: self.clone(),
            namespace: Some(namespace),
            prompt_tokens: Some(prompt_tokens),
            pages,
            committed_tokens: cached_prefix_tokens,
            cached_prefix_tokens,
            prompt_indexed: false,
        })
    }

    /// Create an empty lease for non-cached work such as a pooled embedding sequence.
    pub fn allocate_sequence(&self) -> Result<SequenceCacheLease, EngineError> {
        let pages = self.allocate_for_tokens(0)?;
        Ok(SequenceCacheLease {
            id: next_sequence_lease_id()?,
            cache: self.clone(),
            namespace: None,
            prompt_tokens: None,
            pages,
            committed_tokens: 0,
            cached_prefix_tokens: 0,
            prompt_indexed: true,
        })
    }

    /// Grow one request atomically until every pool can hold the given token extent.
    pub fn grow_for_tokens(
        &self,
        pages: &mut RequestPages,
        token_count: usize,
    ) -> Result<(), EngineError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let counts_by_pool = cache.required_counts(token_count);
        cache.grow_request(pages, &counts_by_pool)
    }

    /// Grow every request in one decoder batch atomically across sequences and cache pools.
    pub(crate) fn grow_batch_for_tokens<'a>(
        &self,
        requests: impl IntoIterator<Item = (&'a mut RequestPages, usize)>,
    ) -> Result<(), EngineError> {
        let mut requests: Vec<_> = requests.into_iter().collect();
        for (pages, _) in &requests {
            self.check_owner(pages)?;
        }
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let pool_count = cache.pool_count();
        let mut added = vec![vec![Vec::new(); pool_count]; requests.len()];
        for (request_index, (pages, token_count)) in requests.iter_mut().enumerate() {
            let pages = &mut **pages;
            let counts = cache.required_counts(*token_count);
            if pages.pool_count() != pool_count || counts.len() != pool_count {
                cache.release_pages(added.iter().flatten().flatten().copied());
                return Err(EngineError::InvalidRequest(
                    "request page table does not match paged-cache pool count".into(),
                ));
            }
            for (pool_index, (&target, current)) in counts.iter().zip(&pages.by_pool).enumerate() {
                let missing = target.saturating_sub(current.len());
                match cache.allocate_with_eviction(pool_index, missing) {
                    Ok(new_pages) => added[request_index][pool_index] = new_pages,
                    Err(error) => {
                        cache.release_pages(added.iter().flatten().flatten().copied());
                        return Err(error);
                    }
                }
            }
        }
        for (request_index, (pages, _)) in requests.iter_mut().enumerate() {
            let pages = &mut **pages;
            for (pool_pages, new_pages) in pages.by_pool.iter_mut().zip(&mut added[request_index]) {
                pool_pages.append(new_pages);
            }
        }
        Ok(())
    }

    fn rollback_request_growth(
        &self,
        pages: &mut RequestPages,
        page_counts: &[usize],
    ) -> Result<(), EngineError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        if page_counts.len() != pages.pool_count()
            || pages
                .by_pool
                .iter()
                .zip(page_counts)
                .any(|(pool_pages, count)| count > &pool_pages.len())
        {
            return Err(EngineError::Internal(
                "cannot roll back a decoder cache reservation to its checkpoint".into(),
            ));
        }
        let released = pages
            .by_pool
            .iter_mut()
            .zip(page_counts)
            .flat_map(|(pool_pages, count)| pool_pages.drain(*count..))
            .collect::<Vec<_>>();
        cache.release_pages(released);
        Ok(())
    }

    /// Index all complete prompt quanta owned by one request for future prefix reuse.
    pub fn insert_prompt_prefix(
        &self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        pages: &RequestPages,
    ) -> Result<bool, EngineError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| EngineError::Internal("paged-cache lock is poisoned".into()))?;
        let pool_count = cache.pools.len();
        let Some(index) = cache.prefix_index.as_ref() else {
            return Ok(false);
        };
        let quantum = index.quantum;
        let pages_per_pool = index.pages_per_pool.clone();
        let pages_per_quantum = index.pages_per_quantum();
        let full_quanta = tokens.len() / quantum;
        if full_quanta == 0 {
            return Ok(false);
        }
        if pages.pool_count() != pool_count {
            return Err(EngineError::InvalidRequest(
                "request page table does not match paged-cache pool count".into(),
            ));
        }
        let mut pages_by_quantum = Vec::with_capacity(full_quanta);
        for quantum_index in 0..full_quanta {
            let mut quantum_pages = Vec::with_capacity(pages_per_quantum);
            for (pool_pages, pages_in_pool) in pages.by_pool.iter().zip(&pages_per_pool) {
                let start = quantum_index.checked_mul(*pages_in_pool).ok_or_else(|| {
                    EngineError::InvalidRequest("prefix quantum page offset overflow".into())
                })?;
                let end = start.checked_add(*pages_in_pool).ok_or_else(|| {
                    EngineError::InvalidRequest("prefix quantum page range overflow".into())
                })?;
                let pool_quantum = pool_pages.get(start..end).ok_or_else(|| {
                    EngineError::InvalidRequest(
                        "request page table lacks a complete prompt quantum".into(),
                    )
                })?;
                quantum_pages.extend_from_slice(pool_quantum);
            }
            pages_by_quantum.push(quantum_pages);
        }
        let PagedCacheInner {
            prefix_index,
            pools,
            ..
        } = &mut *cache;
        let Some(index) = prefix_index.as_mut() else {
            return Ok(false);
        };
        index.insert(namespace.clone(), tokens, &pages_by_quantum, pools)?;
        Ok(true)
    }

    /// Retire every logical pool after device completion becomes uncertain.
    pub fn retire(&self) {
        let Ok(mut cache) = self.inner.lock() else {
            return;
        };
        for pool in cache.pools.values_mut() {
            pool.retire();
        }
    }

    fn check_owner(&self, pages: &RequestPages) -> Result<(), EngineError> {
        if !std::ptr::eq(Arc::as_ptr(&self.inner), pages.cache.as_ptr()) {
            return Err(EngineError::InvalidRequest(
                "request pages belong to another paged cache".into(),
            ));
        }
        Ok(())
    }
}

impl PagedCacheInner {
    fn capacity_count(&self) -> usize {
        self.pools
            .values()
            .fold(0usize, |total, pool| total.saturating_add(pool.capacity()))
    }

    fn resident_count(&self) -> usize {
        self.pools.values().fold(0usize, |total, pool| {
            total.saturating_add(pool.resident_count())
        })
    }

    fn pool_count(&self) -> usize {
        self.pools.len()
    }

    fn grow_request(
        &mut self,
        pages: &mut RequestPages,
        counts_by_pool: &[usize],
    ) -> Result<(), EngineError> {
        if pages.pool_count() != self.pool_count() || counts_by_pool.len() != self.pool_count() {
            return Err(EngineError::InvalidRequest(
                "request page table does not match paged-cache pool count".into(),
            ));
        }
        let mut added_by_pool = vec![Vec::new(); self.pool_count()];
        for (pool_index, (&target, current)) in
            counts_by_pool.iter().zip(&pages.by_pool).enumerate()
        {
            let missing = target.saturating_sub(current.len());
            match self.allocate_with_eviction(pool_index, missing) {
                Ok(added) => added_by_pool[pool_index] = added,
                Err(error) => {
                    self.release_pages(added_by_pool.iter().flatten().copied());
                    return Err(error);
                }
            }
        }
        for (pool_pages, added) in pages.by_pool.iter_mut().zip(added_by_pool) {
            pool_pages.extend(added);
        }
        Ok(())
    }

    /// Evict one least-recently-used prefix leaf whose pages have no live request owners.
    fn evict_lru_prefix(&mut self) -> Result<bool, EngineError> {
        let evicted = match &mut self.prefix_index {
            Some(index) => index.evict_lru_leaf(&mut self.pools)?,
            None => false,
        };
        if evicted {
            metrics::counter!("opt_engine_kv_cache_prefix_evictions_total").increment(1);
        }
        Ok(evicted)
    }

    fn allocate_with_eviction(
        &mut self,
        pool_index: usize,
        count: usize,
    ) -> Result<Vec<PageRef>, EngineError> {
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| EngineError::Config("KV pool index exceeds u32".into()))?,
        );
        loop {
            let allocation = self
                .pools
                .get_mut(&id)
                .ok_or_else(|| EngineError::Internal("missing logical KV pool".into()))?
                .allocate_request(count);
            match allocation {
                Ok(pages) => {
                    metrics::counter!("opt_engine_kv_cache_pages_allocated_total")
                        .increment(u64::try_from(pages.len()).unwrap_or(u64::MAX));
                    add_metric_blocks(&KV_CACHE_RESIDENT_BLOCKS, pages.len());
                    return Ok(pages);
                }
                Err(error @ EngineError::Capacity(_)) => {
                    metrics::counter!("opt_engine_kv_cache_pressure_events_total").increment(1);
                    if !self.evict_lru_prefix()? {
                        metrics::counter!("opt_engine_kv_cache_allocation_failures_total")
                            .increment(1);
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn release_page(&mut self, page: PageRef) -> Result<(), EngineError> {
        self.pools
            .get_mut(&page.pool)
            .ok_or_else(|| EngineError::Internal("request page names unknown KV pool".into()))?
            .release_request(page)
    }

    fn release_pages(&mut self, pages: impl IntoIterator<Item = PageRef>) {
        for page in pages {
            let _ = self.release_page(page);
        }
    }

    fn required_counts(&self, token_count: usize) -> Vec<usize> {
        self.block_tokens
            .iter()
            .map(|block_tokens| token_count.div_ceil(*block_tokens))
            .collect()
    }
}

impl Drop for PagedCacheInner {
    fn drop(&mut self) {
        subtract_metric_blocks(&KV_CACHE_CAPACITY_BLOCKS, self.capacity_count());
        subtract_metric_blocks(&KV_CACHE_RESIDENT_BLOCKS, self.resident_count());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smaller_actual_batches_keep_lookahead_reservations_and_prefix_probe_leaves_one_token() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(4, 16).unwrap()]).unwrap();
        let mut first = cache.allocate_for_tokens(13).unwrap();
        let mut second = cache.allocate_for_tokens(9).unwrap();
        cache.grow_for_tokens(&mut first, 12).unwrap();
        cache
            .grow_batch_for_tokens([(&mut first, 12), (&mut second, 8)])
            .unwrap();
        assert_eq!(first.counts_by_pool(), [4]);
        assert_eq!(second.counts_by_pool(), [3]);
        let cache = PagedCache::new(vec![PagedPoolConfig::new(2, 4).unwrap()]).unwrap();
        let namespace = CacheNamespace::new("revision");
        let pages = cache.allocate_for_tokens(2).unwrap();
        cache
            .insert_prompt_prefix(&namespace, &[1, 2], &pages)
            .unwrap();
        assert_eq!(cache.probe_prefix(&namespace, &[1, 2, 3]), 2);
        assert_eq!(cache.probe_prefix(&namespace, &[1, 2]), 0);
    }

    #[test]
    fn cache_identity_rejects_foreign_and_expired_page_owners() {
        let config = PagedPoolConfig::new(1, 4).unwrap();
        let first = PagedCache::new(vec![config]).unwrap();
        let second = PagedCache::new(vec![config]).unwrap();
        let mut pages = first.allocate_for_tokens(1).unwrap();

        assert!(matches!(
            second.grow_for_tokens(&mut pages, 2),
            Err(EngineError::InvalidRequest(_))
        ));
        assert_eq!(pages.counts_by_pool(), [1]);
        assert!(first.clone().grow_for_tokens(&mut pages, 2).is_ok());

        let mut orphaned_pages = {
            let temporary = PagedCache::new(vec![config]).unwrap();
            temporary.allocate_for_tokens(0).unwrap()
        };
        assert!(orphaned_pages.cache.upgrade().is_none());
        assert!(matches!(
            second.grow_for_tokens(&mut orphaned_pages, 1),
            Err(EngineError::InvalidRequest(_))
        ));
        assert_eq!(orphaned_pages.counts_by_pool(), [0]);
    }

    #[test]
    fn sequence_lease_identity_uses_the_shared_cache_allocation() {
        let config = PagedPoolConfig::new(1, 4).unwrap();
        let cache = PagedCache::new(vec![config]).unwrap();
        let other = PagedCache::new(vec![config]).unwrap();
        let lease = cache
            .reserve_sequence(CacheNamespace::new("lease-identity"), vec![1])
            .unwrap();

        assert!(lease.belongs_to(&cache.clone()));
        assert!(!lease.belongs_to(&other));
    }

    fn index_prompt(
        cache: &PagedCache,
        namespace: CacheNamespace,
        tokens: &[u32],
    ) -> SequenceCacheLease {
        let mut sequence = cache
            .reserve_sequence(namespace, tokens.to_vec())
            .expect("reserve prompt sequence");
        sequence
            .reserve_append(0, tokens)
            .expect("reserve prompt pages");
        sequence
            .commit_append(0, tokens.len())
            .expect("index completed prompt");
        sequence
    }

    #[test]
    fn prefix_reuse_aligns_heterogeneous_pools_to_one_complete_quantum() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 4).expect("valid two-token pool"),
            PagedPoolConfig::new(3, 3).expect("valid three-token pool"),
        ])
        .expect("valid heterogeneous cache");
        let namespace = CacheNamespace::new("model/revision:tenant");
        let tokens = (1..=7).collect::<Vec<_>>();
        let sequence = index_prompt(&cache, namespace.clone(), &tokens);

        assert_eq!(cache.probe_prefix(&namespace, &tokens), 6);
        assert_eq!(cache.probe_prefix(&namespace, &tokens[..5]), 0);
        let reused = cache
            .acquire_prefix_up_to(&namespace, &tokens, tokens.len())
            .unwrap();
        assert_eq!(reused.tokens(), 6);
        assert_eq!(reused.into_pages().counts_by_pool(), vec![3, 2]);
        drop(sequence);
    }

    #[test]
    fn speculative_suffix_is_not_reused_as_accepted_history() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 8).expect("valid test page geometry"),
        ])
        .expect("valid test cache");
        let namespace = CacheNamespace::new("draft-history");
        let history = [10, 11, 12, 13];
        let speculative = [90, 91];

        let mut lease = cache
            .reserve_sequence_with_prefix_limit(namespace.clone(), history.to_vec(), history.len())
            .expect("reserve accepted history");
        lease
            .reserve_append(0, &history)
            .expect("reserve history pages");
        lease
            .commit_append(0, history.len())
            .expect("index accepted history");
        lease
            .reserve_append(history.len(), &speculative)
            .expect("reserve speculative pages");
        lease
            .commit_append(history.len(), speculative.len())
            .expect("complete speculative rows");
        drop(lease);

        let extended_history = [10, 11, 12, 13, 20];
        let next = cache
            .reserve_sequence_with_prefix_limit(
                namespace.clone(),
                extended_history.to_vec(),
                extended_history.len(),
            )
            .expect("reserve next accepted history");
        assert_eq!(next.cached_prefix_tokens(), history.len());

        let speculative_history = [10, 11, 12, 13, 90, 91];
        assert_eq!(
            cache.probe_prefix(&namespace, &speculative_history),
            history.len()
        );
    }

    #[test]
    fn shared_draft_history_lease_indexes_accepted_tokens_before_history_grows() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 8).expect("valid test page geometry"),
        ])
        .expect("valid test cache");
        let namespace = CacheNamespace::new("shared-draft-history");
        let mut history = Arc::new(vec![10, 11, 12, 13]);
        let mut lease = cache
            .reserve_sequence_with_shared_history(
                namespace.clone(),
                Arc::clone(&history),
                history.len(),
            )
            .expect("reserve shared target history");
        assert_eq!(Arc::strong_count(&history), 2);
        lease
            .reserve_append(0, &history)
            .expect("reserve history pages");
        lease
            .commit_append(0, history.len())
            .expect("index accepted history");
        drop(lease);

        Arc::make_mut(&mut history).push(20);

        assert_eq!(cache.probe_prefix(&namespace, &history), 4);
        assert_eq!(cache.probe_prefix(&namespace, &[10, 11, 12, 13, 90, 91]), 4);
    }

    #[test]
    fn failed_batch_growth_rolls_back_every_request_and_pool() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(1, 2).expect("valid first pool"),
            PagedPoolConfig::new(1, 1).expect("valid second pool"),
        ])
        .expect("valid two-pool cache");
        let mut first = cache.allocate_for_tokens(0).unwrap();
        let mut second = cache.allocate_for_tokens(0).unwrap();
        let available_before = [cache.available(0).unwrap(), cache.available(1).unwrap()];

        let error = cache.grow_batch_for_tokens([(&mut first, 1), (&mut second, 1)]);

        assert!(matches!(error, Err(EngineError::Capacity(_))));
        assert_eq!(first.counts_by_pool(), vec![0, 0]);
        assert_eq!(second.counts_by_pool(), vec![0, 0]);
        assert_eq!(
            [cache.available(0).unwrap(), cache.available(1).unwrap()],
            available_before
        );
    }

    #[test]
    fn choice_leases_share_complete_prefix_pages_and_reserve_private_tail_pages() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 5).expect("valid test page geometry"),
        ])
        .expect("valid test cache");
        let namespace = CacheNamespace::new("choice-private-tail-fixture");
        let prefix_pages = cache.allocate_for_tokens(2).unwrap();
        assert!(
            cache
                .insert_prompt_prefix(&namespace, &[10, 11], &prefix_pages)
                .unwrap()
        );
        drop(prefix_pages);

        let mut first = cache
            .reserve_sequence(namespace.clone(), vec![10, 11, 12])
            .unwrap();
        let mut second = cache.reserve_sequence(namespace, vec![10, 11, 13]).unwrap();

        assert_ne!(first.id(), second.id());
        assert_eq!(first.cached_prefix_tokens(), 2);
        assert_eq!(second.cached_prefix_tokens(), 2);
        assert_eq!(cache.available(0).unwrap(), 4);

        first.reserve_append(2, &[12]).unwrap();
        second.reserve_append(2, &[13]).unwrap();

        assert_eq!(cache.available(0).unwrap(), 2);
    }

    #[test]
    fn suffix_eviction_reclaims_a_long_prefix_without_recursive_root_paths() {
        const BLOCKS: usize = 8192;
        let cache = PagedCache::new(vec![PagedPoolConfig::new(1, BLOCKS).unwrap()]).unwrap();
        let namespace = CacheNamespace::new("long-prefix");
        let tokens = (0..BLOCKS as u32).collect::<Vec<_>>();
        let indexed = index_prompt(&cache, namespace.clone(), &tokens);
        drop(indexed);
        let reclaimed = cache.allocate_for_tokens(BLOCKS).unwrap();
        assert_eq!(reclaimed.counts_by_pool(), [BLOCKS]);
        assert_eq!(cache.probe_prefix(&namespace, &tokens), 0);
    }

    #[test]
    fn evicting_branch_leaves_preserves_the_shared_parent_and_lru_order() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(1, 4).unwrap()]).unwrap();
        let namespace = CacheNamespace::new("branching-prefix");
        let first = cache.allocate_for_tokens(2).unwrap();
        cache
            .insert_prompt_prefix(&namespace, &[1, 2], &first)
            .unwrap();
        drop(first);
        let second = cache.allocate_for_tokens(2).unwrap();
        cache
            .insert_prompt_prefix(&namespace, &[1, 3], &second)
            .unwrap();
        drop(second);
        assert!(cache.evict_unused_prefix().unwrap());
        assert_eq!(cache.probe_prefix(&namespace, &[1, 2, 9]), 1);
        assert_eq!(cache.probe_prefix(&namespace, &[1, 3, 9]), 2);
        assert!(cache.evict_unused_prefix().unwrap());
        assert_eq!(cache.probe_prefix(&namespace, &[1, 3, 9]), 1);
        assert!(cache.evict_unused_prefix().unwrap());
        assert_eq!(cache.probe_prefix(&namespace, &[1, 3, 9]), 0);
    }

    #[test]
    fn eviction_skips_prefix_pages_pinned_by_a_live_sequence() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 3).expect("valid test page geometry"),
        ])
        .expect("valid test cache");
        let first_namespace = CacheNamespace::new("model/revision:first");
        let second_namespace = CacheNamespace::new("model/revision:second");
        let first_tokens = [1, 2];
        let second_tokens = [4, 5];
        let first_probe = [1, 2, 3];
        let second_probe = [4, 5, 6];
        let first = index_prompt(&cache, first_namespace.clone(), &first_tokens);
        let second = index_prompt(&cache, second_namespace.clone(), &second_tokens);
        drop(second);

        let allocated = cache.allocate_for_tokens(4).unwrap();

        assert_eq!(allocated.counts_by_pool(), vec![2]);
        assert_eq!(cache.probe_prefix(&first_namespace, &first_probe), 2);
        assert_eq!(cache.probe_prefix(&second_namespace, &second_probe), 0);
        drop((allocated, first));
    }
}
