use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::{
    CacheNamespace, PagedPoolConfig, PrefixCacheEvent, PrefixEventBlock, ServeError,
    pool::{BlockPool, PageRef, PoolId},
};

#[derive(Debug, Default)]
struct RadixNode {
    id: u64,
    event_hash: Option<u64>,
    children: HashMap<Arc<[u32]>, u64>,
    pages: Option<Vec<PageRef>>,
    last_access: u64,
    // Direct parent identity makes leaf removal independent of prefix depth.
    parent: Option<u64>,
    edge: Arc<[u32]>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PrefixCandidate {
    last_access: u64,
    node_id: u64,
    namespace: Arc<CacheNamespace>,
}

#[derive(Clone, Debug)]
pub(super) struct PrefixHit {
    pub(super) tokens: usize,
    /// Every page reference for each matched page quantum, ordered by pool.
    pub(super) pages_by_quantum: Vec<Vec<PageRef>>,
}

fn checked_lcm(left: usize, right: usize) -> Option<usize> {
    let mut a = left;
    let mut b = right;
    while b != 0 {
        (a, b) = (b, a % b);
    }
    (left / a).checked_mul(right)
}

#[derive(Debug)]
pub(super) struct PrefixIndex {
    pub(super) quantum: usize,
    pub(super) pages_per_pool: Vec<usize>,
    pages_per_quantum: usize,
    namespaces: BTreeMap<CacheNamespace, HashMap<Arc<[u32]>, u64>>,
    // Namespace roots hold edges; all page-bearing nodes have stable indexed identities.
    nodes: HashMap<u64, RadixNode>,
    lru: BTreeSet<PrefixCandidate>,
    candidates: HashMap<u64, PrefixCandidate>,
    clock: u64,
    next_node_id: u64,
}

impl PrefixIndex {
    /// Build page-aligned prefix geometry, disabling reuse if one full quantum cannot fit.
    pub(super) fn for_pools(pools: &[PagedPoolConfig]) -> Option<Self> {
        let quantum = pools.iter().try_fold(1usize, |quantum, pool| {
            checked_lcm(quantum, pool.block_tokens)
        })?;
        let pages_per_pool = pools
            .iter()
            .map(|pool| quantum / pool.block_tokens)
            .collect::<Vec<_>>();
        if pools
            .iter()
            .zip(&pages_per_pool)
            .any(|(pool, pages)| *pages > pool.capacity)
        {
            return None;
        }
        let pages_per_quantum = pages_per_pool
            .iter()
            .try_fold(0usize, |total, pages| total.checked_add(*pages))?;
        Some(Self {
            quantum,
            pages_per_pool,
            pages_per_quantum,
            namespaces: BTreeMap::new(),
            nodes: HashMap::new(),
            lru: BTreeSet::new(),
            candidates: HashMap::new(),
            clock: 0,
            next_node_id: 1,
        })
    }

    pub(super) fn pages_per_quantum(&self) -> usize {
        self.pages_per_quantum
    }

    pub(super) const fn event_block_size(&self) -> usize {
        self.quantum
    }

    /// Project resident nodes into request-compatible external hash blocks.
    pub(super) fn snapshot_blocks(&self) -> Vec<PrefixEventBlock> {
        let block_size = self.event_block_size();
        let mut stack = self
            .namespaces
            .iter()
            .flat_map(|(namespace, roots)| {
                roots
                    .values()
                    .map(|node_id| (namespace.clone(), *node_id, 0usize))
            })
            .collect::<Vec<_>>();
        let mut blocks = Vec::new();
        while let Some((namespace, node_id, depth)) = stack.pop() {
            let Some(node) = self.nodes.get(&node_id) else {
                continue;
            };
            if node.pages.is_some() && node.event_hash.is_some() {
                blocks.push((
                    depth,
                    PrefixEventBlock {
                        block_id: node.event_hash.expect("checked above"),
                        parent_block_id: node
                            .parent
                            .and_then(|parent| self.nodes.get(&parent))
                            .and_then(|parent| parent.event_hash),
                        namespace: namespace.clone(),
                        token_ids: node.edge.to_vec(),
                        block_size,
                    },
                ));
            }
            stack.extend(
                node.children
                    .values()
                    .map(|child_id| (namespace.clone(), *child_id, depth + 1)),
            );
        }
        blocks.sort_by(|(left_depth, left), (right_depth, right)| {
            left.namespace
                .cmp(&right.namespace)
                .then_with(|| left_depth.cmp(right_depth))
                .then_with(|| left.block_id.cmp(&right.block_id))
        });
        blocks.into_iter().map(|(_, block)| block).collect()
    }

    /// Return only fully computed common pages below `max_tokens` and leave one prompt token.
    pub(super) fn longest_prefix_up_to(
        &mut self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        max_tokens: usize,
    ) -> PrefixHit {
        let safe_tokens =
            tokens.len().saturating_sub(1).min(max_tokens) / self.quantum * self.quantum;
        if safe_tokens == 0 {
            return PrefixHit {
                tokens: 0,
                pages_by_quantum: Vec::new(),
            };
        }
        self.clock = self.clock.wrapping_add(1);
        let access = self.clock;
        let quantum = self.quantum;
        let Some(root) = self.namespaces.get(namespace) else {
            return PrefixHit {
                tokens: 0,
                pages_by_quantum: Vec::new(),
            };
        };
        let mut next = root.get(&tokens[..quantum]).copied();
        let mut pages_by_quantum = Vec::new();
        let mut matched = 0;
        for (index, chunk) in tokens[..safe_tokens].chunks_exact(quantum).enumerate() {
            let Some(id) = next else {
                break;
            };
            let Some(child) = self.nodes.get_mut(&id) else {
                break;
            };
            debug_assert_eq!(child.edge.as_ref(), chunk);
            let Some(pages) = child.pages.clone() else {
                break;
            };
            child.last_access = access;
            refresh_leaf_candidate(&mut self.lru, &mut self.candidates, namespace, child);
            pages_by_quantum.push(pages);
            matched += quantum;
            next = tokens
                .get((index + 1) * quantum..(index + 2) * quantum)
                .and_then(|chunk| child.children.get(chunk))
                .copied();
        }
        PrefixHit {
            tokens: matched,
            pages_by_quantum,
        }
    }

    /// Return the matching prefix length without touching LRU recency.
    pub(super) fn probe_prefix(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        let safe_tokens = tokens.len().saturating_sub(1) / self.quantum * self.quantum;
        let Some(root) = self.namespaces.get(namespace) else {
            return 0;
        };
        let mut children = root;
        let mut matched = 0;
        for chunk in tokens[..safe_tokens].chunks_exact(self.quantum) {
            let Some(child) = children.get(chunk).and_then(|id| self.nodes.get(id)) else {
                break;
            };
            if child.pages.is_none() {
                break;
            }
            matched += self.quantum;
            children = &child.children;
        }
        matched
    }

    /// Insert complete page quanta only. Each quantum needs all pages for every cache pool.
    pub(super) fn insert(
        &mut self,
        namespace: CacheNamespace,
        tokens: &[u32],
        pages_by_quantum: &[Vec<PageRef>],
        pools: &mut BTreeMap<PoolId, BlockPool>,
        collect_events: bool,
    ) -> Result<Option<Vec<PrefixCacheEvent>>, ServeError> {
        let full_quanta = tokens.len() / self.quantum;
        if pages_by_quantum.len() < full_quanta {
            return Err(ServeError::InvalidRequest(
                "prefix insert lacks completed cache pages".into(),
            ));
        }
        let mut unique_pages = BTreeSet::new();
        for pages in &pages_by_quantum[..full_quanta] {
            if pages.len() != self.pages_per_quantum {
                return Err(ServeError::InvalidRequest(
                    "prefix quantum has an incomplete cache page set".into(),
                ));
            }
            let mut pages_by_pool = vec![0usize; self.pages_per_pool.len()];
            for page in pages {
                if !unique_pages.insert(*page) {
                    return Err(ServeError::InvalidRequest(
                        "prefix insert reuses a page within or across token quanta".into(),
                    ));
                }
                let pool_index = usize::try_from(page.pool.0)
                    .map_err(|_| ServeError::Internal("KV pool index does not fit usize".into()))?;
                let count = pages_by_pool
                    .get_mut(pool_index)
                    .ok_or_else(|| ServeError::Internal("unknown KV pool in prefix page".into()))?;
                *count += 1;
                pools
                    .get(&page.pool)
                    .ok_or_else(|| ServeError::Internal("unknown KV pool in prefix page".into()))?
                    .validate_prefix_retain(*page)?;
            }
            if pages_by_pool != self.pages_per_pool {
                return Err(ServeError::InvalidRequest(
                    "prefix quantum page counts do not match cache pool geometry".into(),
                ));
            }
        }
        let mut existing_children = self.namespaces.get(&namespace);
        let mut missing_subtree = false;
        let mut new_nodes = 0usize;
        for chunk in tokens[..full_quanta * self.quantum].chunks_exact(self.quantum) {
            if missing_subtree {
                new_nodes += 1;
                continue;
            }
            let Some(children) = existing_children else {
                new_nodes += 1;
                missing_subtree = true;
                continue;
            };
            match children.get(chunk) {
                Some(id) => existing_children = self.nodes.get(id).map(|node| &node.children),
                None => {
                    new_nodes += 1;
                    missing_subtree = true;
                }
            }
        }
        let new_nodes = u64::try_from(new_nodes)
            .map_err(|_| ServeError::Internal("radix node count exceeds u64".into()))?;
        self.next_node_id
            .checked_add(new_nodes)
            .ok_or_else(|| ServeError::Internal("radix node ID exhausted".into()))?;
        self.clock = self.clock.wrapping_add(1);
        let access = self.clock;
        self.namespaces.entry(namespace.clone()).or_default();
        let block_size = self.event_block_size();
        let mut events = collect_events.then(Vec::new);
        let event_identity = namespace.event_identity();
        let event_seed = if collect_events {
            event_identity.map(|identity| {
                super::events::PrefixEventJournal::prefix_seed(
                    &identity.model_name,
                    &identity.llmd_cache_salt,
                )
            })
        } else {
            None
        };
        let mut parent = None;
        for (index, chunk) in tokens[..full_quanta * self.quantum]
            .chunks_exact(self.quantum)
            .enumerate()
        {
            let existing = match parent {
                Some(id) => self
                    .nodes
                    .get(&id)
                    .expect("inserted parent")
                    .children
                    .get(chunk),
                None => self
                    .namespaces
                    .get(&namespace)
                    .expect("inserted namespace")
                    .get(chunk),
            }
            .copied();
            let id = if let Some(id) = existing {
                id
            } else {
                let id = self.next_node_id;
                self.next_node_id += 1;
                let edge: Arc<[u32]> = Arc::from(chunk);
                self.nodes.insert(
                    id,
                    RadixNode {
                        id,
                        parent,
                        edge: edge.clone(),
                        ..RadixNode::default()
                    },
                );
                if let Some(parent) = parent {
                    remove_leaf_candidate(&mut self.lru, &mut self.candidates, parent);
                    self.nodes
                        .get_mut(&parent)
                        .expect("inserted parent")
                        .children
                        .insert(edge, id);
                } else {
                    self.namespaces
                        .get_mut(&namespace)
                        .expect("inserted namespace")
                        .insert(edge, id);
                }
                id
            };
            let parent_event_hash = parent
                .and_then(|parent| self.nodes.get(&parent))
                .and_then(|parent| parent.event_hash);
            let child = self.nodes.get_mut(&id).expect("inserted child");
            if child.pages.is_none() {
                let event_hash = event_seed
                    .filter(|_| parent.is_none() || parent_event_hash.is_some())
                    .map(|seed| {
                        super::events::PrefixEventJournal::prefix_hash(
                            seed,
                            chunk,
                            parent_event_hash,
                        )
                    });
                let pages = pages_by_quantum[index].clone();
                for page in &pages {
                    pools
                        .get_mut(&page.pool)
                        .ok_or_else(|| {
                            ServeError::Internal("unknown KV pool in prefix page".into())
                        })?
                        .retain_prefix(*page)?;
                }
                child.pages = Some(pages);
                child.event_hash = event_hash;
                if let (Some(events), Some(block_id)) = (&mut events, event_hash) {
                    events.push(PrefixCacheEvent::BlockStored(PrefixEventBlock {
                        block_id,
                        parent_block_id: parent_event_hash,
                        namespace: namespace.clone(),
                        token_ids: child.edge.to_vec(),
                        block_size,
                    }));
                }
            }
            child.last_access = access;
            refresh_leaf_candidate(&mut self.lru, &mut self.candidates, &namespace, child);
            parent = Some(id);
        }
        Ok(events)
    }

    fn eviction_candidate(&self, pools: &BTreeMap<PoolId, BlockPool>) -> Option<PrefixCandidate> {
        self.lru
            .iter()
            .find(|candidate| {
                let Some(leaf) = self.nodes.get(&candidate.node_id) else {
                    return false;
                };
                leaf.id == candidate.node_id
                    && leaf.last_access == candidate.last_access
                    && leaf.children.is_empty()
                    && leaf.pages.as_ref().is_some_and(|pages| {
                        pages.iter().all(|page| {
                            pools
                                .get(&page.pool)
                                .is_some_and(|pool| pool.evictable(*page))
                        })
                    })
            })
            .cloned()
    }

    pub(super) fn backup_candidate(
        &self,
        pools: &BTreeMap<PoolId, BlockPool>,
    ) -> Option<(CacheNamespace, Vec<u32>)> {
        let candidate = self.eviction_candidate(pools)?;
        let mut edges = Vec::new();
        let mut id = Some(candidate.node_id);
        while let Some(current) = id {
            let node = self.nodes.get(&current)?;
            edges.push(node.edge.as_ref());
            id = node.parent;
        }
        let tokens = edges
            .into_iter()
            .rev()
            .flat_map(|edge| edge.iter().copied())
            .collect();
        Some((candidate.namespace.as_ref().clone(), tokens))
    }

    /// Evict least-recently-used index leaf with no live request or device-work references.
    pub(super) fn evict_lru_leaf(
        &mut self,
        pools: &mut BTreeMap<PoolId, BlockPool>,
        collect_event: bool,
    ) -> Result<(bool, Option<(u64, CacheNamespace)>), ServeError> {
        let candidate = self.eviction_candidate(pools);
        let Some(candidate) = candidate else {
            return Ok((false, None));
        };
        remove_leaf_candidate(&mut self.lru, &mut self.candidates, candidate.node_id);
        let namespace = candidate.namespace.as_ref();
        let leaf = self
            .nodes
            .get_mut(&candidate.node_id)
            .ok_or_else(|| ServeError::Internal("radix eviction node vanished".into()))?;
        let event = if collect_event {
            leaf.event_hash
                .map(|block_hash| (block_hash, candidate.namespace.as_ref().clone()))
        } else {
            None
        };
        if let Some(pages) = leaf.pages.take() {
            for page in pages {
                pools
                    .get_mut(&page.pool)
                    .ok_or_else(|| ServeError::Internal("unknown KV pool in prefix page".into()))?
                    .release_prefix(page)?;
            }
        }
        let mut current = Some(candidate.node_id);
        while let Some(id) = current {
            let node = self.nodes.get(&id).expect("retained radix node");
            if !node.children.is_empty() || node.pages.is_some() {
                break;
            }
            let node = self.nodes.remove(&id).expect("retained radix node");
            remove_leaf_candidate(&mut self.lru, &mut self.candidates, id);
            if let Some(parent) = node.parent {
                let parent_node = self.nodes.get_mut(&parent).expect("retained parent");
                parent_node.children.remove(node.edge.as_ref());
                refresh_leaf_candidate(&mut self.lru, &mut self.candidates, namespace, parent_node);
            } else {
                let root = self
                    .namespaces
                    .get_mut(namespace)
                    .expect("retained namespace");
                root.remove(node.edge.as_ref());
                if root.is_empty() {
                    self.namespaces.remove(namespace);
                }
            }
            current = node.parent;
        }
        Ok((true, event))
    }
}

fn refresh_leaf_candidate(
    lru: &mut BTreeSet<PrefixCandidate>,
    candidates: &mut HashMap<u64, PrefixCandidate>,
    namespace: &CacheNamespace,
    node: &RadixNode,
) {
    let previous = candidates.remove(&node.id);
    if let Some(previous) = &previous {
        lru.remove(previous);
    }
    if node.children.is_empty() && node.pages.is_some() {
        let candidate = PrefixCandidate {
            last_access: node.last_access,
            node_id: node.id,
            namespace: previous.as_ref().map_or_else(
                || Arc::new(namespace.clone()),
                |old| Arc::clone(&old.namespace),
            ),
        };
        lru.insert(candidate.clone());
        candidates.insert(node.id, candidate);
    }
}

fn remove_leaf_candidate(
    lru: &mut BTreeSet<PrefixCandidate>,
    candidates: &mut HashMap<u64, PrefixCandidate>,
    node_id: u64,
) {
    if let Some(candidate) = candidates.remove(&node_id) {
        lru.remove(&candidate);
    }
}
