mod events;
mod lease;
mod llmd;
mod llmd_source;
mod pool;
mod prefix;

use std::collections::BTreeMap;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

pub(crate) use events::{
    PrefixCacheEvent, PrefixEventBlock, PrefixEventJournal, PrefixEventReplay, PrefixEventSnapshot,
};
pub use lease::{PrefixReuse, RequestPages, SequenceCacheLease};
pub(crate) use llmd_source::LlmdEventPublisher;
use pool::{BlockPool, PageRef, PoolId};
use prefix::{PrefixHit, PrefixIndex};

use crate::ServeError;
use crate::request::MediaDigest;
use crate::telemetry::replica_load::{
    KV_CACHE_BLOCKS_CAPACITY_METRIC, KV_CACHE_BLOCKS_RESIDENT_METRIC, KV_CACHE_USAGE_RATIO_METRIC,
    kv_cache_usage_ratio,
};

static NEXT_CACHE_ID: AtomicU64 = AtomicU64::new(1);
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
    let capacity = KV_CACHE_CAPACITY_BLOCKS.load(Ordering::Relaxed);
    let resident = KV_CACHE_RESIDENT_BLOCKS.load(Ordering::Relaxed);
    metrics::gauge!(KV_CACHE_BLOCKS_CAPACITY_METRIC).set(capacity as f64);
    metrics::gauge!(KV_CACHE_BLOCKS_RESIDENT_METRIC).set(resident as f64);
    metrics::gauge!(KV_CACHE_USAGE_RATIO_METRIC)
        .set(kv_cache_usage_ratio(resident, capacity).unwrap_or(0.0));
}

fn next_sequence_lease_id() -> Result<u64, ServeError> {
    NEXT_SEQUENCE_LEASE_ID
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
            current.checked_add(1)
        })
        .map_err(|_| ServeError::Internal("sequence-cache lease ID space exhausted".into()))
}

#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct CacheNamespace {
    scope: String,
    media_digest: Option<MediaDigest>,
    event_identity: Option<CacheEventIdentity>,
}

/// vLLM-compatible event identity projected from this native cache namespace.
///
/// The namespace itself remains the key used by PrefixIndex. These fields are a
/// projection consumed by external KV-event sources. The topic carries the
/// model alias, and the first block carries the request tenant salt.
#[derive(Clone, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(crate) struct CacheEventIdentity {
    pub(crate) model_name: String,
    pub(crate) llmd_cache_salt: String,
    pub(crate) llmd_lora_name: Option<String>,
}

impl CacheNamespace {
    /// Construct the stable model/runtime key that isolates a cache's token prefixes.
    pub fn new(value: impl Into<String>) -> Self {
        Self {
            scope: value.into(),
            media_digest: None,
            event_identity: None,
        }
    }

    pub(crate) fn with_event_identity(mut self, identity: CacheEventIdentity) -> Self {
        self.event_identity = Some(identity);
        self
    }

    pub(crate) fn event_identity(&self) -> Option<&CacheEventIdentity> {
        self.event_identity.as_ref()
    }

    /// Add media content identity to the caller's model- and tenant-scoped cache namespace.
    pub fn with_media_digest(mut self, digest: MediaDigest) -> Self {
        self.media_digest = Some(digest);
        self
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
    pub fn new(block_tokens: usize, capacity: usize) -> Result<Self, ServeError> {
        if block_tokens == 0 || capacity == 0 {
            return Err(ServeError::Config(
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
    id: u64,
    inner: Arc<Mutex<PagedCacheInner>>,
}

#[derive(Debug)]
struct PagedCacheInner {
    pools: BTreeMap<PoolId, BlockPool>,
    block_tokens: Vec<usize>,
    prefix_index: Option<PrefixIndex>,
    prefix_events: Option<Arc<PrefixEventJournal>>,
}

impl PagedCache {
    /// Create logical pools and enable prefix reuse when one aligned quantum fits every pool.
    pub fn new(pool_configs: Vec<PagedPoolConfig>) -> Result<Self, ServeError> {
        Self::new_inner(pool_configs, None)
    }

    pub(crate) fn new_with_event_journal(
        pool_configs: Vec<PagedPoolConfig>,
        prefix_events: Arc<PrefixEventJournal>,
    ) -> Result<Self, ServeError> {
        Self::new_inner(pool_configs, Some(prefix_events))
    }

    fn new_inner(
        pool_configs: Vec<PagedPoolConfig>,
        prefix_events: Option<Arc<PrefixEventJournal>>,
    ) -> Result<Self, ServeError> {
        if pool_configs.is_empty() {
            return Err(ServeError::Config(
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
                        ServeError::Config("paged cache has too many pools".into())
                    })?);
                Ok((id, BlockPool::new(id, config.capacity)?))
            })
            .collect::<Result<BTreeMap<_, _>, ServeError>>()?;
        let id = NEXT_CACHE_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |current| {
                current.checked_add(1)
            })
            .map_err(|_| ServeError::Internal("paged-cache ID space exhausted".into()))?;
        let capacity = pools
            .values()
            .fold(0usize, |total, pool| total.saturating_add(pool.capacity()));
        add_metric_blocks(&KV_CACHE_CAPACITY_BLOCKS, capacity);
        Ok(Self {
            id,
            inner: Arc::new(Mutex::new(PagedCacheInner {
                pools,
                block_tokens,
                prefix_index,
                prefix_events,
            })),
        })
    }

    /// Snapshot live PrefixIndex blocks and the event cut atomically.
    pub(crate) fn prefix_event_snapshot(&self) -> Result<PrefixEventSnapshot, ServeError> {
        // Mutations also hold this mutex before appending to the journal. Keep it held
        // through both the PrefixIndex projection and journal cursor read.
        let cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let journal = cache.prefix_events.as_ref().ok_or_else(|| {
            ServeError::Unsupported("KV event publishing is not enabled for this cache".into())
        })?;
        Ok(journal.snapshot(cache.prefix_index.as_ref()))
    }

    /// Replay retained prefix mutations after `after_sequence`, or require a full snapshot.
    pub(crate) fn prefix_events_after(
        &self,
        after_sequence: Option<u64>,
    ) -> Result<PrefixEventReplay, ServeError> {
        let cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        cache
            .prefix_events
            .as_ref()
            .map(|journal| journal.replay_after(after_sequence))
            .ok_or_else(|| {
                ServeError::Unsupported("KV event publishing is not enabled for this cache".into())
            })
    }

    pub(crate) fn prefix_block_size_tokens(&self) -> Option<usize> {
        self.inner.lock().ok().and_then(|cache| {
            cache
                .prefix_index
                .as_ref()
                .map(PrefixIndex::event_block_size)
        })
    }

    /// Cache identity used by the loaded-decoder adapter to reject pages from another cache.
    pub(super) const fn id(&self) -> u64 {
        self.id
    }

    /// Copy only the decoder's required block IDs for one pool after checking cache ownership.
    pub(super) fn request_blocks(
        &self,
        pages: &RequestPages,
        pool_index: usize,
        required: usize,
    ) -> Result<Vec<u32>, ServeError> {
        self.check_owner(pages)?;
        let pool_pages = pages.by_pool.get(pool_index).ok_or_else(|| {
            ServeError::InvalidRequest("request page table does not match cache pools".into())
        })?;
        if pool_pages.len() < required {
            return Err(ServeError::Capacity(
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
    pub fn available(&self, pool_index: usize) -> Result<usize, ServeError> {
        let cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| ServeError::Config("KV pool index exceeds u32".into()))?,
        );
        cache
            .pools
            .get(&id)
            .map(BlockPool::available)
            .ok_or_else(|| ServeError::Config(format!("unknown KV pool {pool_index}")))
    }

    /// Return one pool's token block size and page capacity for a stage-local cache binding.
    pub(super) fn pool_layout(&self, pool_index: usize) -> Result<(usize, usize), ServeError> {
        let cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let block_tokens = *cache
            .block_tokens
            .get(pool_index)
            .ok_or_else(|| ServeError::Config(format!("unknown KV pool {pool_index}")))?;
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| ServeError::Config("KV pool index exceeds u32".into()))?,
        );
        let capacity = cache
            .pools
            .get(&id)
            .map(|pool| pool.capacity())
            .ok_or_else(|| ServeError::Config(format!("unknown KV pool {pool_index}")))?;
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
    ) -> Result<PrefixReuse, ServeError> {
        self.acquire_prefix_inner(namespace, tokens, max_tokens, true)
    }

    fn acquire_prefix_inner(
        &self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        max_tokens: usize,
        record: bool,
    ) -> Result<PrefixReuse, ServeError> {
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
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
                "opt_serve_kv_cache_prefix_lookups_total",
                "result" => if hit.tokens == 0 { "miss" } else { "hit" }
            )
            .increment(1);
            metrics::counter!("opt_serve_kv_cache_prefix_hit_tokens_total")
                .increment(u64::try_from(hit.tokens).unwrap_or(u64::MAX));
        }
        let mut by_pool = vec![Vec::new(); cache.pools.len()];
        let mut retained = Vec::new();
        for quantum in hit.pages_by_quantum {
            if quantum.len() != pages_per_quantum {
                cache.release_pages(retained.iter().copied());
                return Err(ServeError::Internal(
                    "prefix index returned an incomplete cache quantum".into(),
                ));
            }
            for page in quantum {
                let pool_index = page.pool.0 as usize;
                let Some(pool) = cache.pools.get_mut(&page.pool) else {
                    cache.release_pages(retained.iter().copied());
                    return Err(ServeError::Internal(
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
                cache_id: self.id,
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
    ) -> Result<Option<(CacheNamespace, Vec<u32>, RequestPages)>, ServeError> {
        let candidate = {
            let cache = self
                .inner
                .lock()
                .map_err(|_| ServeError::Internal("paged-cache lock poisoned".into()))?;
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
    pub(crate) fn evict_unused_prefix(&self) -> Result<bool, ServeError> {
        self.inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock poisoned".into()))?
            .evict_lru_prefix()
    }

    /// Allocate pages for a token extent, evicting unused prefix leaves under pressure.
    pub fn allocate_for_tokens(&self, token_count: usize) -> Result<RequestPages, ServeError> {
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let counts_by_pool = cache.required_counts(token_count);
        let mut pages = RequestPages {
            cache_id: self.id,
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
    ) -> Result<SequenceCacheLease, ServeError> {
        self.reserve_sequence_with_prefix_limit(namespace, prompt_tokens, usize::MAX)
    }

    /// Reserve one generation sequence while capping prefix reuse at a safe prompt boundary.
    pub fn reserve_sequence_with_prefix_limit(
        &self,
        namespace: CacheNamespace,
        prompt_tokens: impl Into<Arc<[u32]>>,
        max_cached_prefix_tokens: usize,
    ) -> Result<SequenceCacheLease, ServeError> {
        let prompt_tokens = prompt_tokens.into();
        if prompt_tokens.is_empty() {
            return Err(ServeError::InvalidRequest(
                "a sequence-cache lease requires a non-empty prompt".into(),
            ));
        }
        // PrefixIndex leaves the final prompt position uncached so its next token is computed here.
        let prefix =
            self.acquire_prefix_up_to(&namespace, &prompt_tokens, max_cached_prefix_tokens)?;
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
    pub fn allocate_sequence(&self) -> Result<SequenceCacheLease, ServeError> {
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
    ) -> Result<(), ServeError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let counts_by_pool = cache.required_counts(token_count);
        cache.grow_request(pages, &counts_by_pool)
    }

    /// Grow every request in one decoder batch atomically across sequences and cache pools.
    pub(crate) fn grow_batch_for_tokens<'a>(
        &self,
        requests: impl IntoIterator<Item = (&'a mut RequestPages, usize)>,
    ) -> Result<(), ServeError> {
        let mut requests: Vec<_> = requests.into_iter().collect();
        for (pages, _) in &requests {
            self.check_owner(pages)?;
        }
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        let pool_count = cache.pool_count();
        let mut added = vec![vec![Vec::new(); pool_count]; requests.len()];
        for (request_index, (pages, token_count)) in requests.iter_mut().enumerate() {
            let pages = &mut **pages;
            let counts = cache.required_counts(*token_count);
            if pages.pool_count() != pool_count || counts.len() != pool_count {
                cache.release_pages(added.iter().flatten().flatten().copied());
                return Err(ServeError::InvalidRequest(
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
    ) -> Result<(), ServeError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
        if page_counts.len() != pages.pool_count()
            || pages
                .by_pool
                .iter()
                .zip(page_counts)
                .any(|(pool_pages, count)| count > &pool_pages.len())
        {
            return Err(ServeError::Internal(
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
    ) -> Result<bool, ServeError> {
        self.check_owner(pages)?;
        let mut cache = self
            .inner
            .lock()
            .map_err(|_| ServeError::Internal("paged-cache lock is poisoned".into()))?;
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
            return Err(ServeError::InvalidRequest(
                "request page table does not match paged-cache pool count".into(),
            ));
        }
        let mut pages_by_quantum = Vec::with_capacity(full_quanta);
        for quantum_index in 0..full_quanta {
            let mut quantum_pages = Vec::with_capacity(pages_per_quantum);
            for (pool_pages, pages_in_pool) in pages.by_pool.iter().zip(&pages_per_pool) {
                let start = quantum_index.checked_mul(*pages_in_pool).ok_or_else(|| {
                    ServeError::InvalidRequest("prefix quantum page offset overflow".into())
                })?;
                let end = start.checked_add(*pages_in_pool).ok_or_else(|| {
                    ServeError::InvalidRequest("prefix quantum page range overflow".into())
                })?;
                let pool_quantum = pool_pages.get(start..end).ok_or_else(|| {
                    ServeError::InvalidRequest(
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
            prefix_events,
            ..
        } = &mut *cache;
        let Some(index) = prefix_index.as_mut() else {
            return Ok(false);
        };
        let events = index.insert(
            namespace.clone(),
            tokens,
            &pages_by_quantum,
            pools,
            prefix_events.is_some(),
        )?;
        if let (Some(journal), Some(events)) = (prefix_events.as_ref(), events) {
            journal.record(events)?;
        }
        Ok(true)
    }

    /// Retire every logical pool after device completion becomes uncertain.
    pub fn retire(&self) {
        let Ok(mut cache) = self.inner.lock() else {
            return;
        };
        if let Some(index) = cache.prefix_index.take() {
            if let Some(journal) = &cache.prefix_events {
                let _ = journal.record(vec![PrefixCacheEvent::AllBlocksCleared]);
            }
            drop(index);
        }
        for pool in cache.pools.values_mut() {
            pool.retire();
        }
    }

    fn check_owner(&self, pages: &RequestPages) -> Result<(), ServeError> {
        if pages.cache_id != self.id {
            return Err(ServeError::InvalidRequest(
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
    ) -> Result<(), ServeError> {
        if pages.pool_count() != self.pool_count() || counts_by_pool.len() != self.pool_count() {
            return Err(ServeError::InvalidRequest(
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
    fn evict_lru_prefix(&mut self) -> Result<bool, ServeError> {
        let collect_event = self.prefix_events.is_some();
        let (evicted, event) = match &mut self.prefix_index {
            Some(index) => index.evict_lru_leaf(&mut self.pools, collect_event)?,
            None => (false, None),
        };
        if evicted {
            metrics::counter!("opt_serve_kv_cache_prefix_evictions_total").increment(1);
            if let (Some(journal), Some((block_id, namespace))) = (&self.prefix_events, event) {
                journal.record(vec![PrefixCacheEvent::BlockRemoved {
                    block_id,
                    namespace,
                }])?;
            }
        }
        Ok(evicted)
    }

    fn allocate_with_eviction(
        &mut self,
        pool_index: usize,
        count: usize,
    ) -> Result<Vec<PageRef>, ServeError> {
        let id = PoolId(
            u32::try_from(pool_index)
                .map_err(|_| ServeError::Config("KV pool index exceeds u32".into()))?,
        );
        loop {
            let allocation = self
                .pools
                .get_mut(&id)
                .ok_or_else(|| ServeError::Internal("missing logical KV pool".into()))?
                .allocate_request(count);
            match allocation {
                Ok(pages) => {
                    metrics::counter!("opt_serve_kv_cache_pages_allocated_total")
                        .increment(u64::try_from(pages.len()).unwrap_or(u64::MAX));
                    add_metric_blocks(&KV_CACHE_RESIDENT_BLOCKS, pages.len());
                    return Ok(pages);
                }
                Err(error @ ServeError::Capacity(_)) => {
                    metrics::counter!("opt_serve_kv_cache_pressure_events_total").increment(1);
                    if !self.evict_lru_prefix()? {
                        metrics::counter!("opt_serve_kv_cache_allocation_failures_total")
                            .increment(1);
                        return Err(error);
                    }
                }
                Err(error) => return Err(error),
            }
        }
    }

    fn release_page(&mut self, page: PageRef) -> Result<(), ServeError> {
        self.pools
            .get_mut(&page.pool)
            .ok_or_else(|| ServeError::Internal("request page names unknown KV pool".into()))?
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
    use crate::request::{ContentPart, MediaInput, Prompt};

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

    fn media_namespace(bytes: &[u8]) -> CacheNamespace {
        let prompt = Prompt::Media(vec![ContentPart::Image(MediaInput {
            bytes: bytes.to_vec(),
            mime_type: "image/png".into(),
        })]);
        CacheNamespace::new("model/revision:tenant").with_media_digest(
            prompt
                .media_digest()
                .expect("image prompt has a media digest"),
        )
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
    fn prefix_event_source_snapshots_and_replays_exact_cache_mutations() {
        let events = PrefixEventJournal::new(3);
        let cache =
            PagedCache::new_with_event_journal(vec![PagedPoolConfig::new(2, 4).unwrap()], events)
                .unwrap();
        let namespace =
            CacheNamespace::new("event-source").with_event_identity(CacheEventIdentity {
                model_name: "event-source".into(),
                llmd_cache_salt: "default".into(),
                llmd_lora_name: None,
            });
        let indexed = index_prompt(&cache, namespace.clone(), &[1, 2, 3, 4]);

        let initial = cache.prefix_event_snapshot().unwrap();
        assert_eq!(initial.data_parallel_rank, 3);
        assert_eq!(initial.block_size, Some(2));
        assert_eq!(initial.sequence_cut, Some(0));
        assert_eq!(initial.blocks.len(), 2);
        assert_eq!(
            initial.blocks[1].parent_block_id,
            Some(initial.blocks[0].block_id)
        );
        assert!(matches!(
            cache.prefix_events_after(None).unwrap(),
            PrefixEventReplay::Available(batches)
                if batches.len() == 1 && batches[0].events.len() == 2
        ));

        drop(indexed);
        assert!(cache.evict_unused_prefix().unwrap());
        let after_leaf_eviction = cache.prefix_event_snapshot().unwrap();
        assert_eq!(after_leaf_eviction.sequence_cut, Some(1));
        assert_eq!(after_leaf_eviction.blocks.len(), 1);
        assert!(matches!(
            cache.prefix_events_after(Some(0)).unwrap(),
            PrefixEventReplay::Available(batches)
                if batches.len() == 1
                    && batches[0].sequence == 1
                    && batches[0].events == vec![PrefixCacheEvent::BlockRemoved {
                        block_id: initial.blocks[1].block_id,
                        namespace: initial.blocks[1].namespace.clone(),
                    }]
        ));

        cache.retire();
        let after_clear = cache.prefix_event_snapshot().unwrap();
        assert!(after_clear.blocks.is_empty());
        assert_eq!(after_clear.block_size, None);
        assert_eq!(after_clear.sequence_cut, Some(2));
        assert!(matches!(
            cache.prefix_events_after(Some(1)).unwrap(),
            PrefixEventReplay::Available(batches)
                if batches.len() == 1
                    && batches[0].events == vec![PrefixCacheEvent::AllBlocksCleared]
        ));
    }

    #[test]
    fn event_collection_is_opt_in_for_ordinary_caches() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(2, 4).unwrap()]).unwrap();
        let indexed = index_prompt(&cache, CacheNamespace::new("ordinary"), &[1, 2, 3, 4]);
        assert_eq!(indexed.page_counts(), [2]);
        assert!(matches!(
            cache.prefix_event_snapshot(),
            Err(ServeError::Unsupported(message))
                if message == "KV event publishing is not enabled for this cache"
        ));
    }

    #[test]
    fn concurrent_prefix_snapshots_and_mutations_keep_one_lock_order() {
        use std::sync::Barrier;
        use std::time::Duration;

        let cache = PagedCache::new_with_event_journal(
            vec![PagedPoolConfig::new(2, 4).unwrap()],
            PrefixEventJournal::new(0),
        )
        .unwrap();
        let barrier = Arc::new(Barrier::new(2));
        let (writer_done_sender, writer_done_receiver) = std::sync::mpsc::channel();
        let (reader_done_sender, reader_done_receiver) = std::sync::mpsc::channel();

        let writer_cache = cache.clone();
        let writer_barrier = barrier.clone();
        let writer = std::thread::spawn(move || {
            writer_barrier.wait();
            for token in 0..500u32 {
                let namespace = CacheNamespace::new(format!("concurrent-{token}"));
                let indexed = index_prompt(&writer_cache, namespace, &[token, token + 1]);
                drop(indexed);
                assert!(writer_cache.evict_unused_prefix().unwrap());
            }
            writer_done_sender.send(()).unwrap();
        });

        let reader_cache = cache.clone();
        let reader = std::thread::spawn(move || {
            barrier.wait();
            for _ in 0..500 {
                let snapshot = reader_cache.prefix_event_snapshot().unwrap();
                let _ = reader_cache
                    .prefix_events_after(snapshot.sequence_cut)
                    .unwrap();
            }
            reader_done_sender.send(()).unwrap();
        });

        writer_done_receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("cache mutation worker should not deadlock with snapshots");
        reader_done_receiver
            .recv_timeout(Duration::from_secs(10))
            .expect("snapshot worker should finish alongside cache mutations");
        writer.join().unwrap();
        reader.join().unwrap();
    }

    #[test]
    fn equal_token_prefixes_are_isolated_by_media_content() {
        let cache = PagedCache::new(vec![
            PagedPoolConfig::new(2, 4).expect("valid test page geometry"),
        ])
        .expect("valid test cache");
        let tokens = vec![11, 12, 13, 14];
        let first_media = media_namespace(b"image A");
        let other_media = media_namespace(b"image B");

        let mut sequence = cache
            .reserve_sequence(first_media.clone(), tokens.clone())
            .expect("reserve first media sequence");
        sequence
            .reserve_append(0, &tokens)
            .expect("reserve prompt pages");
        sequence
            .commit_append(0, tokens.len())
            .expect("index completed prompt prefix");

        assert_eq!(cache.probe_prefix(&first_media, &tokens), 2);
        assert_eq!(cache.probe_prefix(&media_namespace(b"image A"), &tokens), 2);
        assert_eq!(cache.probe_prefix(&other_media, &tokens), 0);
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

        assert!(matches!(error, Err(ServeError::Capacity(_))));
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
