//! Bounded host copies of completed prefixes; page IDs are fresh on every restore.
use super::instance::DecoderGroupInstance;
use crate::{
    ServeError,
    execution::{
        cache::{CacheNamespace, SequenceCacheLease},
        model::DecoderBatch,
    },
};
use furiosa_opt_models::{Tensor, host};
use std::collections::VecDeque;

#[derive(Clone)]
struct HostPrefix {
    namespace: CacheNamespace,
    tokens: Vec<u32>,
    layers: Vec<Vec<Tensor<host::Dram>>>,
    bytes: usize,
}
pub(super) struct HostPrefixes {
    budget: usize,
    bytes: usize,
    entries: VecDeque<HostPrefix>,
}
impl HostPrefixes {
    pub(super) fn new(budget: usize) -> Self {
        Self {
            budget,
            bytes: 0,
            entries: VecDeque::new(),
        }
    }
    pub(super) fn clear(&mut self) {
        self.entries.clear();
        self.bytes = 0;
    }
    fn lookup(
        &self,
        namespace: &CacheNamespace,
        tokens: &[u32],
        limit: usize,
        quantum: usize,
    ) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| &entry.namespace == namespace)
            .map(|(index, entry)| {
                let matched = entry
                    .tokens
                    .iter()
                    .zip(tokens)
                    .take_while(|(a, b)| a == b)
                    .count()
                    .min(limit)
                    .min(tokens.len().saturating_sub(1))
                    / quantum
                    * quantum;
                (index, matched)
            })
            .filter(|(_, tokens)| *tokens > 0)
            .max_by_key(|(_, tokens)| *tokens)
    }
    fn insert(&mut self, entry: HostPrefix) {
        if entry.bytes > self.budget {
            return;
        }
        while self.bytes + entry.bytes > self.budget {
            if let Some(old) = self.entries.pop_front() {
                self.bytes -= old.bytes;
            } else {
                break;
            }
        }
        self.bytes += entry.bytes;
        self.entries.push_back(entry);
    }
}
impl DecoderGroupInstance {
    pub(crate) fn host_prefix_tokens(&self, namespace: &CacheNamespace, tokens: &[u32]) -> usize {
        self.host_prefixes
            .lookup(
                namespace,
                tokens,
                tokens.len().saturating_sub(1),
                self.cache.prefix_quantum(),
            )
            .map_or(0, |(_, tokens)| tokens)
    }
    pub(crate) async fn offload_for_batch(
        &mut self,
        batch: &DecoderBatch,
    ) -> Result<(), ServeError> {
        if self.host_prefixes.budget == 0 {
            return Ok(());
        }
        if self.profile.topology.tensor_parallel() != 1 {
            return Err(ServeError::Unsupported(
                "host prefix copies currently use single-chip decoder replicas".into(),
            ));
        }
        let missing = self.stages[0].decoder.missing_pages(batch)?;
        loop {
            let mut has_capacity = true;
            for (pool, missing) in missing.iter().enumerate() {
                has_capacity &= self.cache.available(pool)? >= *missing;
            }
            if has_capacity {
                break;
            }
            let Some((namespace, tokens, pages)) = self.cache.oldest_prefix()? else {
                break;
            };
            let covered = self
                .host_prefixes
                .entries
                .iter()
                .any(|entry| entry.namespace == namespace && entry.tokens.starts_with(&tokens));
            if !covered {
                let bytes = self.stages[0].decoder.prefix_bytes(tokens.len())?;
                if bytes <= self.host_prefixes.budget {
                    let stage = &mut self.stages[0];
                    let layers = stage
                        .decoder
                        .backup_prefix(&mut stage.device, &pages, tokens.len())
                        .await?;
                    self.host_prefixes.insert(HostPrefix {
                        namespace,
                        tokens,
                        layers,
                        bytes,
                    });
                }
            }
            drop(pages);
            if !self.cache.evict_unused_prefix()? {
                break;
            }
        }
        Ok(())
    }
    pub(crate) async fn reserve_restored(
        &mut self,
        namespace: CacheNamespace,
        tokens: Vec<u32>,
        limit: usize,
    ) -> Result<SequenceCacheLease, ServeError> {
        let mut lease = self.cache.reserve_sequence_with_prefix_limit(
            namespace.clone(),
            tokens.clone(),
            limit,
        )?;
        let Some((index, matched)) = self
            .host_prefixes
            .lookup(&namespace, &tokens, limit, self.cache.prefix_quantum())
            .filter(|(_, matched)| *matched > lease.cached_prefix_tokens())
        else {
            return Ok(lease);
        };
        let entry = self
            .host_prefixes
            .entries
            .remove(index)
            .expect("selected host prefix exists");
        self.host_prefixes.entries.push_back(entry.clone());
        self.cache
            .grow_for_tokens(lease.request_pages_mut(), matched)?;
        let stage = &mut self.stages[0];
        if let Err(error) = stage
            .decoder
            .restore_prefix(
                &mut stage.device,
                lease.request_pages(),
                matched,
                &entry.layers,
            )
            .await
        {
            self.cache.retire();
            self.poisoned = true;
            return Err(error);
        }
        lease.restored_prefix(matched)?;
        metrics::counter!("opt_serve_host_prefix_hit_tokens_total").increment(matched as u64);
        Ok(lease)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn entry(tenant: &str, tokens: Vec<u32>, bytes: usize) -> HostPrefix {
        HostPrefix {
            namespace: CacheNamespace::new(tenant),
            tokens,
            layers: Vec::new(),
            bytes,
        }
    }
    #[test]
    fn host_prefixes_preserve_namespace_alignment_and_leave_a_prompt_token() {
        let mut tier = HostPrefixes::new(20);
        tier.insert(entry("a", vec![1, 2, 3, 4], 10));
        assert_eq!(
            tier.lookup(&CacheNamespace::new("a"), &[1, 2, 3, 4, 5], 5, 2),
            Some((0, 4))
        );
        assert_eq!(
            tier.lookup(&CacheNamespace::new("a"), &[1, 2, 3, 4], 4, 2),
            Some((0, 2))
        );
        assert_eq!(
            tier.lookup(&CacheNamespace::new("b"), &[1, 2, 3, 4, 5], 5, 2),
            None
        );
        tier.insert(entry("b", vec![6, 7], 11));
        assert_eq!(tier.bytes, 11);
        assert_eq!(
            tier.lookup(&CacheNamespace::new("a"), &[1, 2, 3, 4, 5], 5, 2),
            None
        );
    }
}
