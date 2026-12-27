//! The cache a decoder's calls attend to: storage a framework allocates from a `Spec`, and
//! the views of it that the decoder's calls borrow.
//!
//! - A spec lists pools, each the tokens a block holds and the bytes a block of one layer spans
//!   (its page), and groups, each layers of one kind whose blocks come from one pool.
//! - A `Cache` holds `blocks` pages of every layer of every group. Paged layers in a group occupy consecutive memory.
//! - A cache serves the decoders whose spec it was allocated for. A decoder's first call builds
//!   its views of the layers; every later call borrows them, one call at a time.

use crate::Error;
use crate::tensor::{DramBuffer, Tensor};
use furiosa_opt_std::prelude::{Device, HbmBuffer};
use std::any::Any;
use std::fmt;
use std::mem;
use std::ops::{Deref, DerefMut, Range};
use std::sync::{Mutex, PoisonError};

/// Attention history window enforced on a cache group.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Window {
    /// Attends to the entire cached history.
    #[default]
    Full,
    /// Sliding window covering the most recent positions.
    Sliding(usize),
    /// Fixed-size chunked attention window.
    Chunked(usize),
    /// Grouped window of `count` groups, each spanning `size` positions.
    Groups { size: usize, count: usize },
}

/// Per-sequence cache addressing for one cache group.
#[non_exhaustive]
#[derive(Clone, Debug)]
pub enum Slot {
    Paged(Vec<u32>),
    Mirrored {
        owner: Vec<u32>,
        replicas: Vec<(usize, Vec<u32>)>,
    },
    Recurrent {
        id: u32,
        restore: Option<u32>,
        save: Option<u32>,
    },
    Cross {
        blocks: Vec<u32>,
        write: Option<Tensor>,
    },
}

/// The cache a decoder's calls read: block formats, and the groups of layers that use them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    /// Block formats, which groups name by index.
    pub pools: Vec<Pool>,
    /// The cached layers, a kind and a pool each; a request names its blocks of every group.
    pub groups: Vec<Group>,
}

/// A block format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Pool {
    /// Tokens one block holds.
    pub block: usize,
    /// Bytes one block of one layer spans: a page.
    pub bytes: usize,
}

/// Layers whose cache has one kind and takes its blocks from one pool.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    /// Index of the pool in `Spec::pools`.
    pub pool: usize,
    /// The model layers the group caches.
    pub layers: Range<usize>,
    pub kind: Kind,
    /// Attention history window enforced on the group.
    pub window: Window,
}

/// What the blocks of a group hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    /// Keys and values of positions, a block of positions each, in the request's block order.
    Paged,
    /// A recurrent state a block: the current one, then one for each draft position.
    Recurrent,
    /// Keys and values of `length` encoder positions, which a call writes once and later calls
    /// read.
    Cross { length: usize },
}

impl Spec {
    /// Maximum blocks whose per-layer byte offsets fit within I32 across all groups, or zero when
    /// any group references an invalid or empty pool.
    pub fn capacity(&self) -> usize {
        if self.groups.is_empty() {
            return 0;
        }
        let mut limit = usize::MAX;
        for group in &self.groups {
            let Some(pool) = self.pools.get(group.pool) else {
                return 0;
            };
            if pool.block == 0 || pool.bytes == 0 {
                return 0;
            }
            limit = limit.min((1usize << 31) / pool.bytes);
        }
        limit
    }

    /// Bytes one block spans on each chip, across all layers of all groups; panics if a group names
    /// no pool.
    pub fn block_bytes(&self) -> usize {
        self.groups
            .iter()
            .map(|group| self.pools[group.pool].bytes * group.layers.len())
            .sum()
    }

    /// Maximum blocks fitting within `bytes_per_chip` across all layers of all groups, capped at
    /// [`Self::capacity`].
    pub fn blocks(&self, bytes_per_chip: usize) -> usize {
        let cap = self.capacity();
        if cap == 0 || bytes_per_chip == 0 {
            return 0;
        }
        let mut per_block = 0usize;
        for group in &self.groups {
            let pool = &self.pools[group.pool];
            let Some(group_bytes) = group.layers.len().checked_mul(pool.bytes) else {
                return 0;
            };
            let Some(total) = per_block.checked_add(group_bytes) else {
                return 0;
            };
            per_block = total;
        }
        if per_block == 0 {
            return 0;
        }
        (bytes_per_chip / per_block).min(cap)
    }

    /// Bytes one layer of each group occupies for `blocks` blocks. Refuses no blocks, a
    /// group of no pool, a pool of empty blocks, and a page whose byte offset passes I32.
    fn sizes(&self, blocks: usize) -> Result<Vec<usize>, Error> {
        let invalid = |message: &str| Error::InvalidInput(message.into());
        if blocks == 0 {
            return Err(invalid("cache blocks must be positive"));
        }
        (self.groups.iter())
            .map(|group| {
                let pool = (self.pools.get(group.pool))
                    .ok_or_else(|| invalid("cache group names no pool"))?;
                if pool.block == 0 || pool.bytes == 0 {
                    return Err(invalid("cache pool has empty blocks"));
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

/// The storage of a spec, with the views one decoder keeps of it.
pub struct Cache {
    /// Each layer's pages back to back, group by group in spec order.
    layers: Vec<HbmBuffer>,
    /// Blocks per layer.
    blocks: usize,
    /// The spec the layers were allocated for.
    spec: Spec,
    views: Mutex<Views>,
}

impl fmt::Debug for Cache {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Cache")
            .field("blocks", &self.blocks)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

/// The views a decoder keeps of a cache's layers.
enum Views {
    /// No call has built any.
    Empty,
    /// Built by a call, and free.
    Free(Box<dyn Any + Send>),
    /// Lent to a call.
    Lent,
}

impl Cache {
    /// Allocate `blocks` blocks of every layer `spec` lists on `device`; block `j` of a layer spans
    /// `j * page..(j + 1) * page`.
    pub fn new(device: &Device, spec: &Spec, blocks: usize) -> Result<Self, Error> {
        let mut layers = Vec::new();
        for (group, size) in spec.groups.iter().zip(spec.sizes(blocks)?) {
            let count = group.layers.len();
            if group.kind == Kind::Paged && count > 1 {
                // A layer entry offsets an indexed DMA from a single, constant-stride block table.
                let bytes = size
                    .checked_mul(count)
                    .ok_or_else(|| Error::InvalidInput("paged cache size overflow".into()))?;
                let backing = HbmBuffer::alloc(device, bytes).map_err(device_error)?;
                for start in (0..bytes).step_by(size) {
                    layers.push(backing.alias(start..start + size).map_err(device_error)?);
                }
            } else {
                for _ in 0..count {
                    layers.push(HbmBuffer::alloc(device, size).map_err(device_error)?);
                }
            }
        }
        Ok(Self {
            layers,
            blocks,
            spec: spec.clone(),
            views: Mutex::new(Views::Empty),
        })
    }

    /// Each layer's storage, group by group in spec order.
    pub fn layers(&self) -> &[DramBuffer] {
        &self.layers
    }

    /// Blocks per layer.
    pub fn blocks(&self) -> usize {
        self.blocks
    }

    /// Total HBM bytes held across all layers of the cache.
    pub fn bytes(&self) -> usize {
        self.layers.iter().map(HbmBuffer::size).sum()
    }

    /// The spec the cache was allocated for.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Storage for model layer `id` within cache `group`, or `None` if out of range.
    pub fn layer(&self, group: usize, id: usize) -> Option<&DramBuffer> {
        let entry = self.spec.groups.get(group)?;
        if !entry.layers.contains(&id) {
            return None;
        }
        let base: usize = self.spec.groups[..group]
            .iter()
            .map(|prior| prior.layers.len())
            .sum();
        self.layers.get(base + (id - entry.layers.start))
    }

    /// The views `build` makes of the layers, lent to one call at a time: the first call that asks
    /// for views of type `V` builds them, and they stay until a call asks for another type.
    pub(super) fn lend<V: Send + 'static>(
        &self,
        build: impl FnOnce(&[HbmBuffer]) -> Result<V, Error>,
    ) -> Result<Lent<'_, V>, Error> {
        let mut slot = self.views.lock().unwrap_or_else(PoisonError::into_inner);
        let views = match mem::replace(&mut *slot, Views::Lent) {
            Views::Lent => {
                return Err(Error::InvalidInput("cache is already borrowed".into()));
            }
            Views::Free(views) => views.downcast::<V>().ok(),
            Views::Empty => None,
        };
        drop(slot);
        let mut lent = Lent { cache: self, views };
        if lent.views.is_none() {
            lent.views = Some(Box::new(build(&self.layers)?));
        }
        Ok(lent)
    }
}

pub(super) fn device_error(source: furiosa_opt_std::Error) -> Error {
    Error::Device {
        path: "cache".into(),
        source,
    }
}

/// A cache's views lent to one call; they return to the cache when the loan drops.
pub(super) struct Lent<'c, V: Send + 'static> {
    cache: &'c Cache,
    /// Present until the loan drops.
    views: Option<Box<V>>,
}

impl<V: Send + 'static> Deref for Lent<'_, V> {
    type Target = V;

    fn deref(&self) -> &V {
        (self.views.as_deref()).unwrap_or_else(|| unreachable!("a loan holds its views"))
    }
}

impl<V: Send + 'static> DerefMut for Lent<'_, V> {
    fn deref_mut(&mut self) -> &mut V {
        (self.views.as_deref_mut()).unwrap_or_else(|| unreachable!("a loan holds its views"))
    }
}

impl<V: Send + 'static> Drop for Lent<'_, V> {
    fn drop(&mut self) {
        let views = match self.views.take() {
            Some(views) => Views::Free(views),
            None => Views::Empty,
        };
        *self
            .cache
            .views
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = views;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::{Dtype, device};

    /// One pool of `bytes`-byte pages, one paged group over `layers`.
    fn paged(bytes: usize, layers: Range<usize>) -> Spec {
        Spec {
            pools: vec![Pool { block: 16, bytes }],
            groups: vec![Group {
                pool: 0,
                layers,
                kind: Kind::Paged,
                window: Window::Full,
            }],
        }
    }

    /// A cache of no storage, for loans whose views read none.
    fn detached() -> Cache {
        Cache {
            layers: Vec::new(),
            blocks: 1,
            spec: paged(64, 0..0),
            views: Mutex::new(Views::Empty),
        }
    }

    /// Every layer of every group holds a page of its pool for each block, group by group.
    #[test]
    fn sizes_each_layer_a_page_a_block() -> Result<(), Error> {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: 2..3,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        let device = furiosa_opt_kernels::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        let layers = cache.layers();
        assert_eq!(
            layers.iter().map(HbmBuffer::size).collect::<Vec<_>>(),
            [192, 192, 96]
        );
        assert_eq!(layers[0].addr() + layers[0].size(), layers[1].addr());
        Ok(())
    }

    /// Each rule refuses a cache that breaks only it, as invalid input with its own message.
    #[test]
    fn refuses_unallocatable_caches() {
        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 1;
        let mut tokenless = paged(64, 0..1);
        tokenless.pools[0].block = 0;
        let cases = [
            (paged(64, 0..1), 0, "cache blocks must be positive"),
            (orphan, 1, "cache group names no pool"),
            (paged(0, 0..1), 1, "cache pool has empty blocks"),
            (tokenless, 1, "cache pool has empty blocks"),
            (
                paged(64, 0..1),
                (1 << 25) + 1,
                "cache blocks pass I32 byte offsets",
            ),
            (
                paged(64, 0..1),
                usize::MAX,
                "cache blocks pass I32 byte offsets",
            ),
        ];
        for (spec, blocks, message) in cases {
            let error = spec.sizes(blocks).expect_err(message);
            assert!(matches!(error, Error::InvalidInput(_)), "{message}");
            assert_eq!(error.to_string(), message);
        }
        assert!(paged(64, 0..1).sizes(1 << 25).is_ok());
    }

    /// The first loan of a type builds its views and later loans borrow them, one at a time; a
    /// loan of another type builds its own in their place.
    #[test]
    fn lends_its_views_to_one_call_at_a_time() -> Result<(), Error> {
        let cache = detached();
        let mut lent = cache.lend(|_| Ok(7u8))?;
        *lent += 1;
        let Some(Error::InvalidInput(reason)) = cache.lend(|_| Ok(0u8)).err() else {
            panic!("a lent cache is refused");
        };
        assert_eq!(reason, "cache is already borrowed");
        drop(lent);
        let built = |_: &[HbmBuffer]| -> Result<u8, Error> { unreachable!("the views exist") };
        assert_eq!(*cache.lend(built)?, 8);
        assert_eq!(*cache.lend(|_| Ok(3u16))?, 3);
        assert_eq!(*cache.lend(|_| Ok(1u8))?, 1);
        Ok(())
    }

    /// `Slot` variants clone without copying device storage.
    #[test]
    fn clones_slots_without_copying_storage() -> Result<(), Error> {
        let device = furiosa_opt_kernels::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let rows = Tensor::<device::Dram>::new(
            HbmBuffer::alloc(&device, 64).map_err(device_error)?,
            vec![2, 16],
            Dtype::Bf16,
        )?;
        let rows_addr = rows.buffer().addr();

        assert!(matches!(
            Slot::Paged(vec![0, 1]).clone(),
            Slot::Paged(ref blocks) if blocks.as_slice() == [0, 1]
        ));
        assert!(matches!(
            Slot::Mirrored {
                owner: vec![2],
                replicas: vec![(1, vec![3])],
            }
            .clone(),
            Slot::Mirrored { ref owner, ref replicas }
                if owner.as_slice() == [2] && replicas.as_slice() == [(1, vec![3])]
        ));
        assert!(matches!(
            Slot::Recurrent {
                id: 4,
                restore: Some(1),
                save: Some(2),
            }
            .clone(),
            Slot::Recurrent {
                id: 4,
                restore: Some(1),
                save: Some(2),
            }
        ));
        assert!(matches!(
            Slot::Cross {
                blocks: vec![5],
                write: Some(rows),
            }
            .clone(),
            Slot::Cross {
                ref blocks,
                write: Some(ref tensor),
            } if blocks.as_slice() == [5] && tensor.buffer().addr() == rows_addr
        ));
        Ok(())
    }

    /// `layer` resolves each `(group, id)` to its exact backing buffer.
    #[test]
    fn resolves_group_layers() -> Result<(), Error> {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: 2..3,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        let device = furiosa_opt_kernels::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        assert_eq!(cache.bytes(), 192 + 192 + 96);
        assert_eq!(cache.layer(0, 0).unwrap().addr(), cache.layers()[0].addr());
        assert_eq!(cache.layer(0, 1).unwrap().addr(), cache.layers()[1].addr());
        assert_eq!(cache.layer(1, 2).unwrap().addr(), cache.layers()[2].addr());
        assert!(cache.layer(0, 2).is_none());
        assert!(cache.layer(1, 0).is_none());
        assert!(cache.layer(2, 0).is_none());
        Ok(())
    }

    /// `capacity` and `blocks` honor the I32 offset cap, sum bytes across all groups and layers,
    /// and return zero for empty budgets or invalid pools.
    #[test]
    fn bounds_capacity_and_block_counts() {
        let mut multi = paged(64, 0..2);
        multi.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        multi.groups.push(Group {
            pool: 1,
            layers: 2..5,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        assert_eq!(multi.capacity(), 1 << 25);
        assert_eq!(multi.blocks(0), 0);
        assert_eq!(multi.blocks(223), 0);
        assert_eq!(multi.blocks(224), 1);
        assert_eq!(multi.blocks(500), 2);
        assert_eq!(multi.blocks(usize::MAX), 1 << 25);

        let mut orphan = paged(64, 0..1);
        orphan.groups[0].pool = 2;
        assert_eq!(orphan.capacity(), 0);
        assert_eq!(orphan.blocks(4096), 0);

        let empty_layers = paged(64, 0..0);
        assert_eq!(empty_layers.capacity(), 1 << 25);
        assert_eq!(empty_layers.blocks(4096), 0);

        let no_groups = Spec {
            pools: vec![Pool {
                block: 16,
                bytes: 64,
            }],
            groups: Vec::new(),
        };
        assert_eq!(no_groups.capacity(), 0);
        assert_eq!(no_groups.blocks(4096), 0);
    }

    /// `block_bytes` is the least budget that fits one more block, across groups of unequal pages.
    #[test]
    fn counts_the_bytes_of_a_block() {
        let mut spec = paged(64, 0..2);
        spec.pools.push(Pool {
            block: 16,
            bytes: 32,
        });
        spec.groups.push(Group {
            pool: 1,
            layers: 2..5,
            kind: Kind::Recurrent,
            window: Window::Full,
        });
        let bytes = spec.block_bytes();
        assert_eq!(bytes, 2 * 64 + 3 * 32);
        for blocks in [1, 2, 7] {
            assert_eq!(spec.blocks(blocks * bytes), blocks);
            assert_eq!(spec.blocks(blocks * bytes - 1), blocks - 1);
        }
        assert_eq!(paged(64, 0..0).block_bytes(), 0);
    }

    /// `Cache::new` allocates every layer's blocks and refuses an empty cache.
    #[test]
    fn allocates_every_layer() -> Result<(), Error> {
        let spec = paged(64, 0..2);
        let device = furiosa_opt_kernels::tests::open(furiosa_opt_std::prelude::Topology {
            chips: 1,
            pes: 8,
        });
        let cache = Cache::new(&device, &spec, 3)?;
        assert_eq!(cache.blocks(), 3);
        assert_eq!(cache.bytes(), 3 * 2 * 64);
        assert!(matches!(
            Cache::new(&device, &spec, 0),
            Err(Error::InvalidInput(_))
        ));
        Ok(())
    }
}
