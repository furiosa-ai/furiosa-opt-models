//! Cache geometry, layer ownership, and allocation validation.

use super::LayerSet;
use crate::LayerRange;
use crate::decoder::Decoder;
use furiosa_opt_models::ops::attention::full::paged::Tiling;
use furiosa_opt_models::tensor::cache::KeyValue;
use furiosa_opt_std::prelude::AxisName;
use std::io;

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSpec {
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    pub groups: Vec<Group>,
}

/// One cache pool and layer set for a decoder with one full-history paged group.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct FullHistoryPagedCache {
    /// The block format used by the group's layers.
    pub pool: Pool,
    /// The checkpoint layers owned by the group.
    pub layers: LayerSet,
}

/// A block format.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    /// Tokens one block holds.
    pub block: usize,
    /// Bytes one block of one layer spans: a page.
    pub bytes: usize,
}

impl Pool {
    /// Bytes of one token row in this block format.
    pub(in crate::decoder) fn bytes_per_token(self) -> io::Result<usize> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if self.block == 0 || self.bytes == 0 {
            return Err(invalid("cache pool has empty blocks"));
        }
        if self.bytes % self.block != 0 {
            return Err(invalid("cache page bytes do not divide into token rows"));
        }
        Ok(self.bytes / self.block)
    }

    /// Validate the key/value row geometry expected by a full-attention framework adapter.
    pub fn validate_full_attention_row_stride(
        self,
        kv_heads: usize,
        head_size: usize,
        element_bytes: usize,
    ) -> io::Result<usize> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if kv_heads == 0 || head_size == 0 || element_bytes == 0 {
            return Err(invalid("full-attention row dimensions must be positive"));
        }
        let expected = KeyValue::SIZE
            .checked_mul(kv_heads)
            .and_then(|bytes| bytes.checked_mul(head_size))
            .and_then(|bytes| bytes.checked_mul(element_bytes))
            .ok_or_else(|| invalid("full-attention row stride overflows"))?;
        let actual = self.bytes_per_token()?;
        if actual != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "cache row stride is {actual} bytes, but full attention requires {expected}"
                ),
            ));
        }
        Ok(actual)
    }
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// Index of the pool in `CacheSpec::pools`.
    pub pool: usize,
    /// The model layers the group caches, in ascending global layer order.
    pub layers: LayerSet,
    pub kind: Kind,
}

/// What the blocks of a group hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Keys and values of positions, with optional sliding-window visibility.
    Paged {
        /// Positions a row attends back to; `None` attends the whole history.
        window: Option<usize>,
    },
    /// A recurrent state a block: the current one, then one for each draft position.
    State,
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

impl CacheSpec {
    /// The cache the calls of `model` read, however their rows' attention is tiled.
    pub fn of<D: Decoder>(model: &D) -> Self {
        model.limits(Tiling::default()).cache
    }

    /// Project global cache groups onto one pipeline stage and rebase their layer indexes locally.
    pub fn for_stage(&self, stage: LayerRange) -> io::Result<Self> {
        self.sizes(1)?;
        let stage = stage.as_range();
        let mut groups = Vec::new();
        for group in &self.groups {
            if let Some(layers) = group.layers.for_stage(stage.clone()) {
                let mut group = group.clone();
                group.layers = layers;
                groups.push(group);
            }
        }
        if groups.is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "pipeline stage has no decoder cache groups",
            ));
        }
        let projected = Self {
            pools: self.pools.clone(),
            groups,
        };
        projected.sizes(1)?;
        Ok(projected)
    }

    /// Resolve the single full-history paged group used by framework block-table adapters.
    pub fn single_full_history_paged(&self) -> io::Result<FullHistoryPagedCache> {
        let unsupported = |message| io::Error::new(io::ErrorKind::Unsupported, message);
        let [group] = self.groups.as_slice() else {
            return Err(unsupported("decoder does not have exactly one cache group"));
        };
        if !matches!(group.kind, Kind::Paged { window: None }) {
            return Err(unsupported(
                "decoder cache is not full-history paged attention",
            ));
        }
        if group.layers.is_empty() {
            return Err(unsupported("decoder cache group has no layers"));
        }
        let pool = *self
            .pools
            .get(group.pool)
            .ok_or_else(|| unsupported("decoder cache group names no pool"))?;
        pool.bytes_per_token()
            .map_err(|error| io::Error::new(io::ErrorKind::Unsupported, error.to_string()))?;
        Ok(FullHistoryPagedCache {
            pool,
            layers: group.layers.clone(),
        })
    }

    /// Bytes required by every cache group across `chips` physical ranks.
    ///
    /// Pool page sizes are per layer and per rank. This returns the aggregate allocation for all
    /// layers, blocks, groups, and ranks, using the same geometry checks as [`super::Cache::new`].
    pub fn allocation_bytes(&self, blocks: usize, chips: usize) -> io::Result<usize> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if chips == 0 {
            return Err(invalid("cache chip count must be positive"));
        }
        let sizes = self.sizes(blocks)?;
        sizes
            .iter()
            .zip(&self.groups)
            .try_fold(0usize, |total, (bytes_per_layer, group)| {
                group
                    .layers
                    .len()
                    .checked_mul(*bytes_per_layer)
                    .and_then(|bytes| bytes.checked_mul(chips))
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(|| invalid("cache allocation size overflows"))
            })
    }

    /// Maximum equal block count for these cache specs within a per-rank byte budget.
    ///
    /// `others` are additional caches that share the same rank-local device memory and block
    /// count, such as a speculative draft decoder. The result also respects every pool's I32 byte
    /// offset limit.
    pub fn max_blocks_for_budget(
        &self,
        budget_bytes: usize,
        others: &[&Self],
    ) -> io::Result<usize> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let mut bytes_per_block = 0usize;
        let mut offset_limit = usize::MAX;
        for spec in std::iter::once(self).chain(others.iter().copied()) {
            let sizes = spec.sizes(1)?;
            for (group, bytes) in spec.groups.iter().zip(sizes) {
                bytes_per_block = bytes_per_block
                    .checked_add(bytes)
                    .ok_or_else(|| invalid("cache block allocation size overflows"))?;
                let pool = &spec.pools[group.pool];
                offset_limit = offset_limit.min((1usize << 31) / pool.bytes);
            }
        }
        if bytes_per_block == 0 {
            return Err(invalid("cache block allocation size is empty"));
        }
        Ok((budget_bytes / bytes_per_block).min(offset_limit))
    }

    /// Bytes one layer of each group occupies for `blocks` blocks. Refuses no blocks or groups,
    /// an empty group, a group without a pool, an empty pool, and a page whose byte offset passes
    /// I32.
    pub(super) fn sizes(&self, blocks: usize) -> io::Result<Vec<usize>> {
        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        if blocks == 0 {
            return Err(invalid("cache blocks must be positive"));
        }
        if self.groups.is_empty() {
            return Err(invalid("cache must contain at least one group"));
        }
        (self.groups.iter())
            .map(|group| {
                if group.layers.is_empty() {
                    return Err(invalid("cache group must contain at least one layer"));
                }
                let pool = (self.pools.get(group.pool))
                    .ok_or_else(|| invalid("cache group names no pool"))?;
                match group.kind {
                    Kind::Paged { window } => {
                        if window == Some(0) {
                            return Err(invalid("paged cache window must be positive"));
                        }
                        pool.bytes_per_token()?;
                    }
                    Kind::State | Kind::Cross { .. } if pool.block == 0 || pool.bytes == 0 => {
                        return Err(invalid("cache pool has empty blocks"));
                    }
                    Kind::State | Kind::Cross { .. } => {}
                }
                // A device table holds a page's byte offset within its layer as an I32.
                let size = (blocks.checked_mul(pool.bytes))
                    .filter(|&size| size <= 1 << 31)
                    .ok_or_else(|| invalid("cache blocks pass I32 byte offsets"))?;
                Ok(size)
            })
            .collect()
    }
}
