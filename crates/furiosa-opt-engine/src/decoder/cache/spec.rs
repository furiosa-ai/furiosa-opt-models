//! Cache geometry, layer ownership, and allocation validation.

use crate::decoder::Decoder;
use std::io;

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheSpec {
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    pub groups: Vec<Group>,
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
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// Index of the pool in `CacheSpec::pools`.
    pub pool: usize,
    /// The model layers the group caches, in ascending global layer order.
    pub layers: std::ops::Range<usize>,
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
    pub fn of(model: &Decoder) -> Self {
        model.limits().cache
    }

    /// Total cache allocation across all layers and chips for `blocks` blocks.
    pub fn allocation_bytes(&self, blocks: usize, chips: usize) -> io::Result<usize> {
        let invalid = || {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "cache allocation size overflows or has no chips",
            )
        };
        if chips == 0 {
            return Err(invalid());
        }
        let bytes = self.sizes(blocks)?.into_iter().zip(&self.groups).try_fold(
            0usize,
            |total, (size, group)| {
                size.checked_mul(group.layers.len())
                    .and_then(|bytes| total.checked_add(bytes))
                    .ok_or_else(invalid)
            },
        )?;
        bytes.checked_mul(chips).ok_or_else(invalid)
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
