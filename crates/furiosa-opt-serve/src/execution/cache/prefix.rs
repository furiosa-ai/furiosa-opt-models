use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

use super::{
    CacheNamespace, PagedPoolConfig, ServeError,
    pool::{BlockPool, PageRef, PoolId},
};

#[derive(Debug, Default)]
struct RadixNode {
    id: u64,
    children: HashMap<Arc<[u32]>, RadixNode>,
    pages: Option<Vec<PageRef>>,
    last_access: u64,
    path: Option<Arc<PathLink>>,
}

#[derive(Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PathLink {
    parent: Option<Arc<PathLink>>,
    edge: Arc<[u32]>,
}

#[derive(Clone, Debug, Eq, Ord, PartialEq, PartialOrd)]
struct PrefixCandidate {
    last_access: u64,
    node_id: u64,
    namespace: Arc<CacheNamespace>,
    path: Arc<PathLink>,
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
    namespaces: BTreeMap<CacheNamespace, RadixNode>,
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
            lru: BTreeSet::new(),
            candidates: HashMap::new(),
            clock: 0,
            next_node_id: 1,
        })
    }

    pub(super) fn pages_per_quantum(&self) -> usize {
        self.pages_per_quantum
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
        let Self {
            namespaces,
            lru,
            candidates,
            ..
        } = self;
        let Some(mut node) = namespaces.get_mut(namespace) else {
            return PrefixHit {
                tokens: 0,
                pages_by_quantum: Vec::new(),
            };
        };
        let mut pages_by_quantum = Vec::new();
        let mut matched = 0;
        for chunk in tokens[..safe_tokens].chunks_exact(quantum) {
            let Some(child) = node.children.get_mut(chunk) else {
                break;
            };
            let Some(pages) = child.pages.clone() else {
                break;
            };
            child.last_access = access;
            refresh_leaf_candidate(lru, candidates, namespace, child);
            pages_by_quantum.push(pages);
            matched += quantum;
            node = child;
        }
        PrefixHit {
            tokens: matched,
            pages_by_quantum,
        }
    }

    /// Return the matching prefix length without touching LRU recency.
    pub(super) fn probe_prefix(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        let safe_tokens = tokens.len().saturating_sub(1) / self.quantum * self.quantum;
        let Some(mut node) = self.namespaces.get(namespace) else {
            return 0;
        };
        let mut matched = 0;
        for chunk in tokens[..safe_tokens].chunks_exact(self.quantum) {
            let Some(child) = node.children.get(chunk) else {
                break;
            };
            if child.pages.is_none() {
                break;
            }
            matched += self.quantum;
            node = child;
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
    ) -> Result<(), ServeError> {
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
        let mut existing_node = self.namespaces.get(&namespace);
        let mut missing_subtree = false;
        let mut new_nodes = 0usize;
        for chunk in tokens[..full_quanta * self.quantum].chunks_exact(self.quantum) {
            if missing_subtree {
                new_nodes += 1;
                continue;
            }
            let Some(parent) = existing_node else {
                new_nodes += 1;
                missing_subtree = true;
                continue;
            };
            match parent.children.get(chunk) {
                Some(child) => existing_node = Some(child),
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
        let namespace_key = namespace.clone();
        let quantum = self.quantum;
        let Self {
            namespaces,
            lru,
            candidates,
            next_node_id,
            ..
        } = self;
        let mut node = namespaces.entry(namespace).or_default();
        for (index, chunk) in tokens[..full_quanta * quantum]
            .chunks_exact(quantum)
            .enumerate()
        {
            if !node.children.contains_key(chunk) {
                remove_leaf_candidate(lru, candidates, node.id);
                let id = *next_node_id;
                *next_node_id = (*next_node_id)
                    .checked_add(1)
                    .ok_or_else(|| ServeError::Internal("radix node ID exhausted".into()))?;
                let edge: Arc<[u32]> = Arc::from(chunk);
                let path = Arc::new(PathLink {
                    parent: node.path.clone(),
                    edge: Arc::clone(&edge),
                });
                node.children.insert(
                    edge,
                    RadixNode {
                        id,
                        path: Some(path),
                        ..RadixNode::default()
                    },
                );
            }
            let child = node.children.get_mut(chunk).expect("inserted above");
            if child.pages.is_none() {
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
            }
            child.last_access = access;
            refresh_leaf_candidate(lru, candidates, &namespace_key, child);
            node = child;
        }
        Ok(())
    }

    fn eviction_candidate(&self, pools: &BTreeMap<PoolId, BlockPool>) -> Option<PrefixCandidate> {
        self.lru
            .iter()
            .find(|candidate| {
                let Some(root) = self.namespaces.get(candidate.namespace.as_ref()) else {
                    return false;
                };
                let path = path_edges(&candidate.path);
                let Some(leaf) = node_at_path(root, &path) else {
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
        let tokens = path_edges(&candidate.path)
            .into_iter()
            .flat_map(|edge| edge.iter().copied())
            .collect();
        Some((candidate.namespace.as_ref().clone(), tokens))
    }

    /// Evict least-recently-used index leaf with no live request or device-work references.
    pub(super) fn evict_lru_leaf(
        &mut self,
        pools: &mut BTreeMap<PoolId, BlockPool>,
    ) -> Result<bool, ServeError> {
        let candidate = self.eviction_candidate(pools);
        let Some(candidate) = candidate else {
            return Ok(false);
        };
        remove_leaf_candidate(&mut self.lru, &mut self.candidates, candidate.node_id);
        let namespace = candidate.namespace.as_ref().clone();
        let path = path_edges(&candidate.path);
        let Self {
            namespaces,
            lru,
            candidates,
            ..
        } = self;
        let root = namespaces
            .get_mut(&namespace)
            .expect("indexed candidate namespace exists");
        let leaf = node_at_path_mut(root, &path)
            .ok_or_else(|| ServeError::Internal("radix eviction path vanished".into()))?;
        if let Some(pages) = leaf.pages.take() {
            for page in pages {
                pools
                    .get_mut(&page.pool)
                    .ok_or_else(|| ServeError::Internal("unknown KV pool in prefix page".into()))?
                    .release_prefix(page)?;
            }
        }
        prune_path(root, &path);
        if root.children.is_empty() && root.pages.is_none() {
            namespaces.remove(&namespace);
        } else {
            let mut parent = root;
            for edge in path.iter().take(path.len().saturating_sub(1)) {
                let Some(child) = parent.children.get_mut(*edge) else {
                    break;
                };
                if child.children.is_empty() && child.pages.is_some() {
                    refresh_leaf_candidate(lru, candidates, &namespace, child);
                    break;
                }
                parent = child;
            }
        }
        Ok(true)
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
        let Some(path) = node.path.as_ref() else {
            return;
        };
        let candidate = PrefixCandidate {
            last_access: node.last_access,
            node_id: node.id,
            namespace: previous.as_ref().map_or_else(
                || Arc::new(namespace.clone()),
                |old| Arc::clone(&old.namespace),
            ),
            path: Arc::clone(path),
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

fn path_edges(path: &PathLink) -> Vec<&[u32]> {
    let mut edges = Vec::new();
    let mut link = Some(path);
    while let Some(current) = link {
        edges.push(current.edge.as_ref());
        link = current.parent.as_deref();
    }
    edges.reverse();
    edges
}

fn node_at_path<'a>(node: &'a RadixNode, path: &[&[u32]]) -> Option<&'a RadixNode> {
    let mut node = node;
    for edge in path {
        node = node.children.get(*edge)?;
    }
    Some(node)
}

fn node_at_path_mut<'a>(mut node: &'a mut RadixNode, path: &[&[u32]]) -> Option<&'a mut RadixNode> {
    for edge in path {
        node = node.children.get_mut(*edge)?;
    }
    Some(node)
}

fn prune_path(node: &mut RadixNode, path: &[&[u32]]) -> bool {
    if path.is_empty() {
        return node.children.is_empty() && node.pages.is_none();
    }
    let edge = &path[0];
    let Some(child) = node.children.get_mut(*edge) else {
        return false;
    };
    let remove = prune_path(child, &path[1..]);
    if remove {
        node.children.remove(*edge);
    }
    node.children.is_empty() && node.pages.is_none()
}
