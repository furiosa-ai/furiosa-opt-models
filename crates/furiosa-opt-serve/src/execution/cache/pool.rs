use std::collections::BTreeSet;

use super::{KV_CACHE_RESIDENT_BLOCKS, ServeError, subtract_metric_blocks};

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct PoolId(pub(super) u32);

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub(super) struct PageRef {
    pub(super) pool: PoolId,
    pub(super) block: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum BlockState {
    Free,
    Resident,
}

#[derive(Clone, Debug)]
struct BlockMeta {
    state: BlockState,
    request_refs: usize,
    prefix_refs: usize,
}

#[derive(Debug)]
pub(super) struct BlockPool {
    id: PoolId,
    blocks: Vec<BlockMeta>,
    free: BTreeSet<u32>,
    retired: bool,
}

impl BlockPool {
    pub(super) fn new(id: PoolId, block_count: usize) -> Result<Self, ServeError> {
        if block_count == 0 || block_count > u32::MAX as usize {
            return Err(ServeError::Config(
                "KV pool block_count must fit nonzero u32 IDs".into(),
            ));
        }
        let blocks = (0..block_count)
            .map(|_| BlockMeta {
                state: BlockState::Free,
                request_refs: 0,
                prefix_refs: 0,
            })
            .collect();
        let free = (0..block_count as u32).collect();
        Ok(Self {
            id,
            blocks,
            free,
            retired: false,
        })
    }

    #[cfg(test)]
    pub(super) fn available(&self) -> usize {
        self.free.len()
    }

    pub(super) fn capacity(&self) -> usize {
        self.blocks.len()
    }

    pub(super) fn resident_count(&self) -> usize {
        self.blocks
            .iter()
            .filter(|block| block.state == BlockState::Resident)
            .count()
    }

    /// Allocate private pages for one live sequence. Prefixes cannot see these pages, and the
    /// request reference keeps them unavailable until the sequence ends.
    pub(super) fn allocate_request(&mut self, count: usize) -> Result<Vec<PageRef>, ServeError> {
        if self.retired {
            return Err(ServeError::Capacity("KV pool is retired".into()));
        }
        if self.free.len() < count {
            return Err(ServeError::Capacity(format!(
                "KV pool {} lacks {count} blocks",
                self.id.0
            )));
        }
        let ids: Vec<_> = self.free.iter().take(count).copied().collect();
        for &block in &ids {
            self.free.remove(&block);
            let meta = &mut self.blocks[block as usize];
            debug_assert_eq!(meta.state, BlockState::Free);
            meta.state = BlockState::Resident;
            meta.request_refs = 1;
        }
        Ok(ids
            .into_iter()
            .map(|block| PageRef {
                pool: self.id,
                block,
            })
            .collect())
    }

    pub(super) fn retain_request(&mut self, page: PageRef) -> Result<(), ServeError> {
        let meta = self.resident_meta_mut(page)?;
        meta.request_refs = meta
            .request_refs
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("KV request reference overflow".into()))?;
        Ok(())
    }

    pub(super) fn release_request(&mut self, page: PageRef) -> Result<(), ServeError> {
        let meta = self.resident_meta_mut(page)?;
        meta.request_refs = meta
            .request_refs
            .checked_sub(1)
            .ok_or_else(|| ServeError::Internal("KV request reference underflow".into()))?;
        self.maybe_free(page.block);
        Ok(())
    }

    pub(super) fn retain_prefix(&mut self, page: PageRef) -> Result<(), ServeError> {
        let meta = self.resident_meta_mut(page)?;
        meta.prefix_refs = meta
            .prefix_refs
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("KV prefix reference overflow".into()))?;
        Ok(())
    }

    pub(super) fn release_prefix(&mut self, page: PageRef) -> Result<(), ServeError> {
        let meta = self.resident_meta_mut(page)?;
        meta.prefix_refs = meta
            .prefix_refs
            .checked_sub(1)
            .ok_or_else(|| ServeError::Internal("KV prefix reference underflow".into()))?;
        self.maybe_free(page.block);
        Ok(())
    }

    pub(super) fn retire(&mut self) {
        // An uncertain accepted write makes every physical block unsafe to recycle.
        self.retired = true;
        self.free.clear();
    }

    pub(super) fn evictable(&self, page: PageRef) -> bool {
        self.blocks
            .get(page.block as usize)
            .is_some_and(|meta| meta.state == BlockState::Resident && meta.request_refs == 0)
    }

    fn meta_mut(&mut self, page: PageRef) -> Result<&mut BlockMeta, ServeError> {
        if page.pool != self.id {
            return Err(ServeError::Internal(
                "page belongs to another KV pool".into(),
            ));
        }
        self.blocks
            .get_mut(page.block as usize)
            .ok_or_else(|| ServeError::Internal("KV block ID out of range".into()))
    }

    fn resident_meta_mut(&mut self, page: PageRef) -> Result<&mut BlockMeta, ServeError> {
        let meta = self.meta_mut(page)?;
        if meta.state != BlockState::Resident {
            return Err(ServeError::Internal("KV page is not resident".into()));
        }
        Ok(meta)
    }

    pub(super) fn validate_resident(&self, page: PageRef) -> Result<(), ServeError> {
        if page.pool != self.id {
            return Err(ServeError::Internal(
                "page belongs to another KV pool".into(),
            ));
        }
        let meta = self
            .blocks
            .get(page.block as usize)
            .ok_or_else(|| ServeError::Internal("KV block ID out of range".into()))?;
        if meta.state != BlockState::Resident {
            return Err(ServeError::Internal("KV page is not resident".into()));
        }
        Ok(())
    }

    pub(super) fn validate_prefix_retain(&self, page: PageRef) -> Result<(), ServeError> {
        self.validate_resident(page)?;
        self.blocks[page.block as usize]
            .prefix_refs
            .checked_add(1)
            .ok_or_else(|| ServeError::Internal("KV prefix reference overflow".into()))?;
        Ok(())
    }

    fn maybe_free(&mut self, block: u32) {
        let meta = &mut self.blocks[block as usize];
        if meta.state == BlockState::Resident
            && meta.request_refs == 0
            && meta.prefix_refs == 0
            && !self.retired
        {
            *meta = free_meta();
            self.free.insert(block);
            subtract_metric_blocks(&KV_CACHE_RESIDENT_BLOCKS, 1);
        }
    }
}

fn free_meta() -> BlockMeta {
    BlockMeta {
        state: BlockState::Free,
        request_refs: 0,
        prefix_refs: 0,
    }
}
